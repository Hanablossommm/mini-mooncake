"""CPU test of the wire protocol and evidence checks with a scripted runner."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from threading import Barrier, Thread
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import unittest

from nanovllm.engine.sequence import Sequence
from nanovllm.m0_client import stream
from nanovllm.m0_server import M0Server, parse_batch
from nanovllm.m0_verify import check_stream, verify


class ScriptedEngine:
    def __init__(self):
        self.config = SimpleNamespace(hf_config=SimpleNamespace(vocab_size=256),
                                      kvcache_block_size=256, num_kvcache_blocks=16,
                                      max_model_len=128, max_num_seqs=8)
        self.tokenizer = SimpleNamespace(
            eos_token_id=0,
            apply_chat_template=lambda *args, **kwargs: "EOS",
            encode=lambda text, **kwargs: list(text.encode()),
        )
        self.active = []

    def add_request(self, ids, params):
        seq = Sequence(ids, params)
        self.active.append(seq)
        return seq.seq_id

    def is_finished(self):
        return not self.active

    def step_tokens(self):
        emitting = self.active.copy()
        for seq in emitting:
            index = seq.num_completion_tokens
            eos = seq.prompt_token_ids == list(b"EOS") and index == 2
            seq.append_token(0 if eos else index + 100)
            if eos and not seq.ignore_eos:
                seq.finish_reason = "eos"
            elif seq.num_completion_tokens == seq.max_tokens:
                seq.finish_reason = "length"
            if seq.finish_reason is not None:
                self.active.remove(seq)
        return emitting, 0

    def generate(self, prompts, params, use_tqdm=False):
        # Independent expected fixture for the verifier's offline path.
        return [{"text": "", "token_ids": tokens}
                for tokens in ([100, 101, 0], [100], list(range(100, 112)))]


class M0Test(unittest.TestCase):
    def test_verifier_saves_concurrent_streams(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            summary = verify(ScriptedEngine(), output, "fixture")
            self.assertEqual(summary["matched_tokens_per_client"], 16)
            self.assertTrue(summary["passed"])
            for index in (1, 2):
                records = [json.loads(line) for line in
                           (output / f"online-{index}.ndjson").read_text().splitlines()]
                self.assertGreater(records[0]["started_ns"], 0)
                self.assertEqual(len(records), 17)
            self.assertTrue((output / "offline.json").is_file())
            self.assertTrue((output / "resolved_input.json").is_file())

    def test_fragment_boundaries_and_invalid_batch(self):
        engine = ScriptedEngine()
        with M0Server(("127.0.0.1", 0), engine) as server:
            running = Thread(target=server.serve_forever)
            running.start()
            try:
                connection = HTTPConnection(*server.server_address)
                connection.request("POST", "/generate", body=b'{"id":"incomplete","text":"X"}\n',
                                   headers={"Content-Type": "application/x-ndjson"})
                with connection.getresponse() as response:
                    self.assertEqual(response.status, 400)
                connection.close()
                self.assertTrue(engine.is_finished())

                lines = [b'{"id":"eos","text":"E"}\n', b'{"id":"eos","text":"OS"}\n',
                         b'{"id":"eos","end":true,"max_tokens":5}\n',
                         b'{"id":"b","token_ids":[7]}\n',
                         b'{"id":"b","end":true,"max_tokens":1,"ignore_eos":true}\n']
                wire = b"".join(lines)
                barrier = Barrier(2)

                def client():
                    barrier.wait(timeout=5)
                    return list(stream(*server.server_address,
                                       (wire[i:i + 1] for i in range(len(wire)))))

                with ThreadPoolExecutor(max_workers=2) as pool:
                    clients = [pool.submit(client) for _ in range(2)]
                    for future in clients:
                        check_stream(
                            parse_batch(lines),
                            [{"token_ids": [100, 101, 0]}, {"token_ids": [100]}],
                            future.result(timeout=5),
                            0,
                        )
                self.assertTrue(engine.is_finished())
            finally:
                server.shutdown()
                running.join()


if __name__ == "__main__":
    unittest.main()
