"""Compare a local KV handoff against ordinary single-request inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .m0_server import create_engine, load_settings, parse_batch, prepare_batch
from .m0_verify import environment, make_input, require, write_json
from .sampling_params import SamplingParams


def verify(engine, output, eos_prompt):
    from .engine.single_gpu_pd import generate_with_handoff

    fixtures = prepare_batch(engine, parse_batch(make_input(engine, eos_prompt)))
    eos_fixture, one_fixture, _ = fixtures
    unit = engine.tokenizer.encode(" Continue the sequence: 1, 2, 3,", add_special_tokens=False)
    block_size = engine.config.kvcache_block_size
    manager = engine.scheduler.block_manager
    free_pages = len(manager.free_block_ids)
    cases = []
    for length in (block_size - 1, block_size, block_size + 1):
        prompt = (unit * ((length + len(unit) - 1) // len(unit)))[:length]
        cases.append((f"prompt-{length}", prompt,
                      SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)))
    cases.extend((one_fixture, eos_fixture))
    completed = []
    for name, prompt, params in cases:
        engine.add_request(prompt, params)
        while not engine.is_finished():
            sequences, _ = engine.step_tokens()
        baseline = sequences[0]
        actual = generate_with_handoff(engine, prompt, params)
        expected_reason = "eos" if name == "eos" else "length"
        write_json(output / f"{name}.json", {
            "prompt_token_ids": prompt,
            "sampling": vars(params),
            "baseline": {"token_ids": baseline.completion_token_ids,
                         "finish_reason": baseline.finish_reason},
            "handoff": actual,
        })
        require(actual["token_ids"] == baseline.completion_token_ids, f"{name}: token mismatch")
        require(actual["finish_reason"] == baseline.finish_reason == expected_reason,
                f"{name}: unexpected finish reason")
        require(engine.is_finished() and not manager.used_block_ids
                and actual["free_pages_after"] == free_pages, f"{name}: leaked KV pages")
        if len(baseline.completion_token_ids) == 1:
            require(actual["packed_bytes"] == 0 and not actual["destination_pages"],
                    f"{name}: KV transfer should be skipped on first-token termination")
        else:
            source, destination = actual["source_pages"], actual["destination_pages"]
            require(actual["kv_equal"] and actual["kv_tokens"] == len(prompt)
                    and not set(source) & set(destination), f"{name}: invalid KV handoff")
            if len(destination) > 1:
                require(any(abs(a - b) > 1 for a, b in zip(destination, destination[1:])),
                        f"{name}: expected non-contiguous destination pages")
        if name.startswith("prompt-"):
            expected_pages = (len(prompt) + block_size) // block_size
            require(len(actual["first_decode_pages"]) == expected_pages,
                    f"{name}: unexpected page count at the first decode step")
        completed.append(name)
    return {"passed": True, "cases": completed}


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
