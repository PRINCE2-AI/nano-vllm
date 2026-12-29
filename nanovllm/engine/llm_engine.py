import asyncio
from dataclasses import dataclass
from typing import AsyncIterator

from nanovllm.config import EngineConfig
from nanovllm.core.block_manager import BlockManager
from nanovllm.core.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sampler import sample_token
from nanovllm.sequence import SamplingParams, Sequence


@dataclass(frozen=True)
class GenerationEvent:
    sequence: Sequence
    token_id: int
    finished: bool


class LLMEngine:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.model_runner = ModelRunner(config)
        self.block_manager = BlockManager(
            self.model_runner.num_blocks, config.block_size
        )
        self.scheduler = Scheduler(config, self.block_manager)
        self._next_sequence_id = 0

    def add_request(
        self, prompt_token_ids: list[int], sampling_params: SamplingParams
    ) -> Sequence:
        if len(prompt_token_ids) + sampling_params.max_tokens > self.config.max_model_len:
            raise ValueError(
                f"prompt plus max_tokens exceeds max_model_len={self.config.max_model_len}"
            )
        cache_capacity = self.model_runner.num_blocks * self.config.block_size
        if len(prompt_token_ids) + sampling_params.max_tokens > cache_capacity:
            raise ValueError(
                f"prompt plus max_tokens exceeds KV-cache capacity of {cache_capacity} tokens"
            )
        sequence = Sequence(
            self._next_sequence_id,
            list(prompt_token_ids),
            sampling_params,
        )
        self._next_sequence_id += 1
        self.scheduler.add_sequence(sequence)
        return sequence

    def cancel_request(self, sequence: Sequence) -> None:
        self.scheduler.finish_sequence(sequence)

    def step(self) -> list[GenerationEvent]:
        output = self.scheduler.schedule()
        if not output.scheduled:
            return []
        logits = self.model_runner.run(output.scheduled, self.block_manager)
        if len(logits) != len(output.scheduled):
            raise RuntimeError("model runner returned a different number of logits than scheduled inputs")
        events: list[GenerationEvent] = []
        for item, sequence_logits in zip(output.scheduled, logits):
            sequence = item.sequence
            if sequence.is_finished or sequence.num_computed_tokens < len(sequence.token_ids):
                continue
            token_id = sample_token(sequence_logits, sequence)
            sequence.append_token(token_id)
            finished = sequence.is_finished
            events.append(GenerationEvent(sequence, token_id, finished))
            if finished:
                self.scheduler.finish_sequence(sequence)
        return events

    def generate(
        self, prompt_token_ids: list[int], sampling_params: SamplingParams
    ) -> list[int]:
        sequence = self.add_request(prompt_token_ids, sampling_params)
        try:
            while not sequence.is_finished:
                self.step()
            return list(sequence.output_token_ids)
        finally:
            if sequence.status.name != "FINISHED":
                self.cancel_request(sequence)


class AsyncLLMEngine:
    def __init__(self, engine: LLMEngine) -> None:
        self.engine = engine
        self._queues: dict[
            int, asyncio.Queue[GenerationEvent | Exception | None]
        ] = {}
        self._lock = asyncio.Lock()
        self._worker: asyncio.Task[None] | None = None

    async def stream(
        self, prompt_token_ids: list[int], sampling_params: SamplingParams
    ) -> AsyncIterator[int]:
        async with self._lock:
            sequence = self.engine.add_request(prompt_token_ids, sampling_params)
            queue: asyncio.Queue[GenerationEvent | Exception | None] = asyncio.Queue()
            self._queues[sequence.seq_id] = queue
            if self._worker is None or self._worker.done():
                self._worker = asyncio.create_task(self._run())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                if isinstance(event, Exception):
                    raise event
                yield event.token_id
                if event.finished:
                    break
        finally:
            async with self._lock:
                self._queues.pop(sequence.seq_id, None)
                if not sequence.is_finished:
                    self.engine.cancel_request(sequence)

    async def _run(self) -> None:
        while self._queues:
            async with self._lock:
                if not self._queues:
                    return
                try:
                    events = await asyncio.to_thread(self.engine.step)
                except Exception as error:
                    for queue in self._queues.values():
                        queue.put_nowait(error)
                        queue.put_nowait(None)
                    return
                for event in events:
                    queue = self._queues.get(event.sequence.seq_id)
                    if queue is not None:
                        queue.put_nowait(event)
                        if event.finished:
                            queue.put_nowait(None)
                active_ids = {
                    sequence.seq_id
                    for sequence in (*self.engine.scheduler.waiting, *self.engine.scheduler.running)
                }
                for seq_id, queue in list(self._queues.items()):
                    if seq_id not in active_ids and queue.empty():
                        queue.put_nowait(None)
            if not events:
                await asyncio.sleep(0.001)
