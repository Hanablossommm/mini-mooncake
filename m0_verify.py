"""Run the offline/HTTP parity check and retain evidence, including on failure."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
from shutil import which
from subprocess import run
import sys
from threading import Barrier, Thread
from time import time_ns

from .m0_client import stream
from .m0_server import M0Server, create_engine, load_settings, parse_batch, prepare_batch


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def environment():
    packages = {}
    for package in ("torch", "triton", "transformers", "flash-attn", "xxhash", "numpy",
                    "safetensors", "tqdm"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    report = {
        "platform": platform.platform(),
        "python": sys.version,
        "packages": packages,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "started_unix_ns": time_ns(),
        "devices": [],
    }
    if which("nvidia-smi"):
        result = run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15)
        report["nvidia_smi"] = dict(returncode=result.returncode, stdout=result.stdout,
                                    stderr=result.stderr)
    try:
        import torch

        report["torch_cuda"] = torch.version.cuda
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            report["devices"].append(dict(name=props.name, memory_bytes=props.total_memory,
                                          capability=list(torch.cuda.get_device_capability(index))))
    except (ImportError, RuntimeError, OSError) as error:
        report["cuda_probe_error"] = str(error)
    root = Path(__file__).parent
    report["source_sha256"] = {
        str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
        if path.parent == root or path.parent.name in ("engine", "layers", "models", "utils")
        if "build" not in path.relative_to(root).parts
    }
    return report


def make_input(engine, eos_prompt):
    eos_ids = engine.tokenizer.apply_chat_template(
        [{"role": "user", "content": eos_prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    eos_ids = engine.tokenizer.encode(eos_ids, add_special_tokens=False)
    middle = max(1, len(eos_ids) // 2)
    records = [
        {"id": "eos", "token_ids": eos_ids[:middle]},
        {"id": "one", "text": "The capital of "},
        {"id": "concurrent", "text": "Continue the numbers: 1, 2"},
        {"id": "eos", "token_ids": eos_ids[middle:]},
        {"id": "one", "text": "France is"},
        {"id": "concurrent", "text": ", 3,"},
        {"id": "one", "end": True, "max_tokens": 1, "ignore_eos": True},
        {"id": "concurrent", "end": True, "max_tokens": 12, "ignore_eos": True},
        {"id": "eos", "end": True, "max_tokens": 64},
    ]
    return [json.dumps(record, ensure_ascii=False).encode() + b"\n" for record in records]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_stream(batch, expected, events, eos):
    by_id = {request_id: [] for request_id, _, _ in batch}
    for event in events:
        request_id = event["id"]
        previous = by_id[request_id]
        require(event["index"] == len(previous), f"{request_id}: wrong token index")
        if previous:
            require(previous[-1]["finish_reason"] is None, f"{request_id}: token after finish")
            gap = event["received_ns"] - previous[-1]["received_ns"]
            require(event["inter_token_ns"] == gap >= 0 and event["ttft_ns"] is None,
                    f"{request_id}: invalid inter-token timing")
        else:
            require(event["ttft_ns"] >= 0 and event["inter_token_ns"] is None,
                    f"{request_id}: invalid first-token timing")
        previous.append(event)
    for (request_id, _, params), output in zip(batch, expected, strict=True):
        received = by_id[request_id]
        tokens = [event["token_id"] for event in received]
        require(tokens == output["token_ids"] and tokens, f"{request_id}: token mismatch")
        reason = "eos" if request_id == "eos" else "length"
        require(received[-1]["finish_reason"] == reason, f"{request_id}: expected {reason}")
        if reason == "eos":
            require(tokens[-1] == eos and eos not in tokens[:-1], "EOS was not handled correctly")
        else:
            require(len(tokens) == params.max_tokens, f"{request_id}: wrong max_tokens")
    # All requests in this fixture fit into a single prefill step.
    require([event["id"] for event in events[:len(batch)]] == list(by_id),
            "concurrent requests did not emit their first tokens in the same step")


def verify(engine, output, eos_prompt):
    lines = make_input(engine, eos_prompt)
    (output / "input.ndjson").write_bytes(b"".join(lines))
    batch = parse_batch(lines)
    prepared = prepare_batch(engine, batch)
    write_json(output / "resolved_input.json", [
        {"id": request_id, "token_ids": ids, "sampling": vars(params)}
        for request_id, ids, params in prepared
    ])
    # Give the offline entry point the same complete prompts the online entry reconstructs.
    expected = engine.generate([prompt for _, prompt, _ in batch], [p for _, _, p in batch],
                               use_tqdm=False)
    write_json(output / "offline.json", [
        dict(result, id=request_id) for (request_id, _, _), result in zip(batch, expected, strict=True)
    ])

    with M0Server(("127.0.0.1", 0), engine) as server:
        serving = Thread(target=server.serve_forever)
        serving.start()
        try:
            barrier = Barrier(2, timeout=10)

            def run_client(index):
                events = []
                with (output / f"online-{index}.ndjson").open("w") as raw:
                    def record_start(started_ns):
                        print(json.dumps({"started_ns": started_ns}), file=raw, flush=True)

                    barrier.wait()
                    # Transport chunk boundaries intentionally split NDJSON records.
                    chunks = (part for line in lines for part in (line[:5], line[5:]))
                    for event in stream(*server.server_address, chunks, on_start=record_start):
                        print(json.dumps(event), file=raw, flush=True)
                        events.append(event)
                return events

            with ThreadPoolExecutor(max_workers=2) as clients:
                futures = [clients.submit(run_client, index) for index in (1, 2)]
                results = [future.result() for future in futures]
        finally:
            server.shutdown()
            serving.join()

    for events in results:
        check_stream(batch, expected, events, engine.tokenizer.eos_token_id)
    return {"passed": True, "online_clients": len(results),
            "matched_tokens_per_client": sum(len(result["token_ids"]) for result in expected),
            "cases": [request_id for request_id, _, _ in batch]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings")
    parser.add_argument("output", type=Path, help="new evidence directory")
    parser.add_argument("--eos-prompt", default="Reply with exactly OK and nothing else.")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    try:
        write_json(args.output / "environment.json", environment())
        settings = load_settings(args.settings)
        write_json(args.output / "configuration.json",
                   {"engine": settings, "eos_prompt": args.eos_prompt})
        engine = create_engine(settings)
        try:
            write_json(args.output / "effective_configuration.json", {
                field.name: (engine.config.hf_config.to_dict() if field.name == "hf_config"
                             else getattr(engine.config, field.name))
                for field in fields(engine.config)
            })
            summary = verify(engine, args.output, args.eos_prompt)
        finally:
            engine.exit()
    except Exception as error:
        write_json(args.output / "summary.json",
                   {"passed": False, "error": f"{type(error).__name__}: {error}"})
        raise
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
