"""Single-GPU M0 HTTP entry point."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from .sampling_params import SamplingParams

MAX_BODY_BYTES = 4 * 1024 * 1024


def load_settings(path):
    settings = json.loads(Path(path).read_text())
    settings["model"] = str(Path(settings["model"]).expanduser().resolve())
    settings.update(tensor_parallel_size=1, enforce_eager=True, enable_prefix_cache=False,
                    kvcache_block_size=256)
    return settings


def create_engine(settings):
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("M0 requires exactly one visible CUDA GPU; set CUDA_VISIBLE_DEVICES")
    from .llm import LLM

    return LLM(**settings)


def parse_batch(lines):
    requests = {}
    for line in lines:
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"]:
            raise ValueError("each record requires a nonempty string id")
        request_id = record["id"]
        if request_id not in requests:
            requests[request_id] = (None, [], None)
        kind, parts, params = requests[request_id]
        if params is not None:
            raise ValueError(f"request {request_id} already ended")
        if record.get("end") is True and record.keys() <= {"id", "end", "max_tokens", "ignore_eos"}:
            ignore_eos = record.get("ignore_eos", False)
            if not parts or type(ignore_eos) is not bool:
                raise ValueError("end requires input and a boolean ignore_eos")
            params = SamplingParams(temperature=0, max_tokens=record.get("max_tokens", 64),
                                    ignore_eos=ignore_eos)
            requests[request_id] = (kind, parts, params)
        elif record.keys() == {"id", "text"} and isinstance(record["text"], str) and kind in (None, "text"):
            parts.append(record["text"])
            requests[request_id] = ("text", parts, None)
        elif record.keys() == {"id", "token_ids"} and kind in (None, "token_ids"):
            ids = record["token_ids"]
            if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
                raise ValueError("token_ids must be a list of nonnegative integers")
            parts.extend(ids)
            requests[request_id] = ("token_ids", parts, None)
        else:
            raise ValueError("expected a text fragment, token_ids fragment, or end record")
    if not requests or any(params is None for _, _, params in requests.values()):
        raise ValueError("the body must contain a batch and end every request")
    return [(request_id, "".join(parts) if kind == "text" else parts, params)
            for request_id, (kind, parts, params) in requests.items()]


def prepare_batch(engine, batch):
    prepared = []
    required_blocks = 0
    config = engine.config
    if len(batch) > config.max_num_seqs:
        raise ValueError("batch exceeds max_num_seqs")
    for request_id, prompt, params in batch:
        ids = engine.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
        if not ids or any(token >= config.hf_config.vocab_size for token in ids):
            raise ValueError(f"invalid prompt tokens for request {request_id}")
        # The final sampled token is returned without a subsequent KV write.
        context_length = len(ids) + params.max_tokens - 1
        if context_length > config.max_model_len:
            raise ValueError(f"request {request_id} exceeds max_model_len")
        blocks, remainder = divmod(context_length, config.kvcache_block_size)
        required_blocks += blocks + bool(remainder)
        prepared.append((request_id, ids, params))
    if required_blocks > config.num_kvcache_blocks:
        raise ValueError("batch exceeds available KV cache")
    return prepared


class M0Server(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 16

    def __init__(self, address, engine):
        self.engine = engine
        self.batch_lock = Lock()
        super().__init__(address, M0Handler)


class M0Handler(BaseHTTPRequestHandler):
    # HTTP/1.0 responses are close-delimited. The request may use HTTP/1.1 chunking.
    def setup(self):
        self.request.settimeout(60)
        super().setup()

    def body_chunks(self):
        encoding = self.headers.get("Transfer-Encoding")
        length = self.headers.get("Content-Length")
        if encoding is None:
            size = int(length) if length is not None else -1
            if not 0 <= size <= MAX_BODY_BYTES:
                raise ValueError("invalid Content-Length")
            while size:
                data = self.rfile.read(min(size, 8192))
                if not data:
                    raise ValueError("truncated request body")
                size -= len(data)
                yield data
            return
        if encoding.lower() != "chunked" or length is not None:
            raise ValueError("expected chunked encoding or Content-Length")
        total = 0
        while True:
            header = self.rfile.readline(1024)
            if not header.endswith(b"\r\n"):
                raise ValueError("invalid chunk header")
            size = int(header.split(b";", 1)[0].strip(), 16)
            total += size
            if size < 0 or total > MAX_BODY_BYTES:
                raise ValueError("invalid chunk size or body too large")
            if size == 0:
                while True:
                    trailer = self.rfile.readline(1024)
                    if trailer == b"\r\n":
                        return
                    if not trailer.endswith(b"\r\n"):
                        raise ValueError("invalid chunk trailer")
                    total += len(trailer)
                    if total > MAX_BODY_BYTES:
                        raise ValueError("body too large")
            data = self.rfile.read(size)
            if len(data) != size or self.rfile.read(2) != b"\r\n":
                raise ValueError("truncated request chunk")
            yield data

    def body_lines(self):
        pending = bytearray()
        for chunk in self.body_chunks():
            lines = chunk.split(b"\n")
            pending.extend(lines[0])
            for line in lines[1:]:
                yield pending
                pending = bytearray(line)
        if pending:
            yield pending

    def do_POST(self):
        if self.path != "/generate":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/x-ndjson":
            self.send_error(415, "expected application/x-ndjson")
            return
        try:
            batch = parse_batch(self.body_lines())
        except (ValueError, TimeoutError) as error:
            self.send_error(400, explain=str(error))
            return
        # Preserve the offline batch shape when multiple clients arrive concurrently.
        with self.server.batch_lock:
            engine = self.server.engine
            try:
                prepared = prepare_batch(engine, batch)
            except ValueError as error:
                self.send_error(400, explain=str(error))
                return
            if not engine.is_finished():
                self.send_error(503, "engine has unfinished work")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            request_ids = {engine.add_request(ids, params): request_id
                           for request_id, ids, params in prepared}
            connected = True
            while not engine.is_finished():
                seqs, _ = engine.step_tokens()
                for seq in seqs:
                    event = {
                        "id": request_ids[seq.seq_id],
                        "index": seq.num_completion_tokens - 1,
                        "token_id": seq.last_token,
                        "finish_reason": seq.finish_reason,
                    }
                    if connected:
                        try:
                            self.wfile.write(json.dumps(event).encode() + b"\n")
                            self.wfile.flush()
                        except OSError:
                            connected = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    engine = create_engine(load_settings(args.settings))
    try:
        with M0Server((args.host, args.port), engine) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
