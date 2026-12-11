"""Send NDJSON input and record timings as complete token records arrive."""
from __future__ import annotations

import argparse
import json
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter_ns


def stream(host, port, input_chunks, *, timeout=300, on_start=None):
    """Yield records with monotonic arrival time, TTFT, and per-request token gap."""
    connection = HTTPConnection(host, port, timeout=timeout)
    last_token_ns = {}
    started_ns = perf_counter_ns()
    try:
        if on_start is not None:
            on_start(started_ns)
        connection.request("POST", "/generate", body=input_chunks, encode_chunked=True,
                           headers={"Content-Type": "application/x-ndjson"})
        with connection.getresponse() as response:
            if response.status != 200:
                detail = response.read().decode(errors="replace")
                raise RuntimeError(f"HTTP {response.status} {response.reason}\n{detail}")
            for line in response:
                received_ns = perf_counter_ns()
                event = json.loads(line)
                previous_ns = last_token_ns.get(event["id"])
                last_token_ns[event["id"]] = received_ns
                yield dict(
                    event,
                    received_ns=received_ns,
                    ttft_ns=received_ns - started_ns if previous_ns is None else None,
                    inter_token_ns=received_ns - previous_ns if previous_ns is not None else None,
                )
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="NDJSON input file, or - to read stdin")
    parser.add_argument("output", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import sys

    with args.output.open("x") as output:
        if args.input == "-":
            for event in stream(args.host, args.port, sys.stdin.buffer):
                print(json.dumps(event), file=output, flush=True)
        else:
            with open(args.input, "rb") as source:
                for event in stream(args.host, args.port, source):
                    print(json.dumps(event), file=output, flush=True)


if __name__ == "__main__":
    main()
