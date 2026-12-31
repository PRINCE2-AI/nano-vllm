"""Exercise the benchmark over a real loopback socket without model weights."""
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class BenchmarkTests(unittest.TestCase):
    def test_warmup_and_request_counts(self):
        class Handler(BaseHTTPRequestHandler):
            calls = 0

            def do_POST(self):
                length = int(self.headers['Content-Length'])
                payload = json.loads(self.rfile.read(length))
                self.assert_request(payload)
                type(self).calls += 1
                body = json.dumps({'usage': {'completion_tokens': 3}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def assert_request(self, payload):
                assert self.path == '/v1/chat/completions'
                assert payload['model'] == 'fake-model'

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'results.json'
                script = Path(__file__).resolve().parents[1] / 'benchmarks' / 'bench_nanovllm.py'
                subprocess.run([sys.executable, str(script), '--url',
                                f'http://127.0.0.1:{server.server_port}',
                                '--model', 'fake-model', '--requests', '4',
                                '--concurrency', '2', '--warmup-requests', '2',
                                '--max-tokens', '3', '--output', str(output)],
                               check=True, capture_output=True, timeout=30)
                result = json.loads(output.read_text())[0]
                self.assertEqual(result['requests'], 4)
                self.assertEqual(result['output_tokens'], 12)
                self.assertEqual(Handler.calls, 6)
                self.assertGreater(result['tokens_per_second'], 0)
                self.assertGreaterEqual(result['p99_latency_seconds'], result['median_latency_seconds'])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
