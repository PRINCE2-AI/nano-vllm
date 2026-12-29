"""CPU integration tests exercise the actual server and scheduler with a tiny runner."""
import asyncio
import unittest
from types import SimpleNamespace

try:
    import httpx
    import torch
    from nanovllm.config import EngineConfig
    from nanovllm.core.block_manager import BlockManager
    from nanovllm.core.scheduler import Scheduler
    from nanovllm.engine.llm_engine import AsyncLLMEngine, LLMEngine
    from nanovllm.server.api_server import create_app
except ImportError:
    httpx = None


@unittest.skipIf(httpx is None, "API test dependencies required")
class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        class Tokenizer:
            eos_token_id = 9
            def apply_chat_template(self, *args, **kwargs):
                return {"input_ids": [1, 2, 3]}
            def decode(self, tokens, **kwargs):
                return ''.join(str(t) for t in tokens if t != 9)

        class Runner:
            tokenizer = Tokenizer()
            num_blocks = 16
            def run(self, scheduled, block_manager):
                return [torch.tensor([0., 0., 4., 0., 0., 0., 0., 0., 0., 0.])
                        for _ in scheduled]

        self.engine = LLMEngine.__new__(LLMEngine)
        self.engine.config = EngineConfig(model='test-model', block_size=4,
                                          max_num_seqs=4, max_batch_tokens=8,
                                          max_model_len=32)
        self.engine.model_runner = Runner()
        self.engine.block_manager = BlockManager(16, 4)
        self.engine.scheduler = Scheduler(self.engine.config, self.engine.block_manager)
        self.engine._next_sequence_id = 0
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(
            app=create_app(AsyncLLMEngine(self.engine))), base_url='http://test')

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_concurrent_stream_and_cleanup(self):
        payload = {'model': 'test-model', 'messages': [{'role': 'user', 'content': 'hello'}],
                   'temperature': 0, 'max_tokens': 4}
        responses = await asyncio.gather(*(self.client.post('/v1/chat/completions', json=payload)
                                           for _ in range(12)))
        for response in responses:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['usage']['completion_tokens'], 4)
        response = await self.client.post('/v1/chat/completions', json={**payload, 'stream': True})
        self.assertEqual(response.status_code, 200)
        self.assertIn('data: [DONE]', response.text)
        metrics = (await self.client.get('/metrics')).json()
        self.assertEqual(metrics['kv_cache_blocks_used'], 0)
        self.assertEqual(metrics['waiting_sequences'], 0)
        self.assertEqual(metrics['running_sequences'], 0)

    async def test_unknown_model_is_rejected(self):
        response = await self.client.post('/v1/chat/completions', json={
            'model': 'other', 'messages': [{'role': 'user', 'content': 'hello'}]})
        self.assertEqual(response.status_code, 404)

    async def test_one_hundred_requests_release_cache(self):
        payload = {'model': 'test-model', 'messages': [{'role': 'user', 'content': 'hi'}],
                   'max_tokens': 2, 'temperature': 0}
        for _ in range(10):
            responses = await asyncio.gather(*(self.client.post('/v1/chat/completions', json=payload)
                                               for _ in range(10)))
            self.assertTrue(all(response.status_code == 200 for response in responses))
            self.assertEqual(self.engine.block_manager.num_used_blocks, 0)

    async def test_cancelling_stream_releases_blocks(self):
        from nanovllm.sequence import SamplingParams
        async_engine = AsyncLLMEngine(self.engine)
        stream = async_engine.stream([1, 2, 3], SamplingParams(max_tokens=20))
        self.assertEqual(await anext(stream), 2)
        await stream.aclose()
        self.assertEqual(self.engine.block_manager.num_used_blocks, 0)
        self.assertFalse(self.engine.scheduler.running)
        self.assertFalse(self.engine.scheduler.waiting)
