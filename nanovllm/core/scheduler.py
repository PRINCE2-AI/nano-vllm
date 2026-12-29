from collections import deque
from dataclasses import dataclass
from typing import Deque

from nanovllm.config import EngineConfig
from nanovllm.core.block_manager import BlockManager
from nanovllm.sequence import Sequence, SequenceStatus


@dataclass(frozen=True)
class ScheduledSequence:
    sequence: Sequence
    token_ids: list[int]
    is_prefill: bool
    position: int


@dataclass(frozen=True)
class SchedulerOutput:
    scheduled: list[ScheduledSequence]
    preempted: list[Sequence]


class Scheduler:
    def __init__(self, config: EngineConfig, block_manager: BlockManager) -> None:
        self.config = config
        self.block_manager = block_manager
        self.waiting: Deque[Sequence] = deque()
        self.running: list[Sequence] = []

    def add_sequence(self, sequence: Sequence) -> None:
        if sequence.status not in {SequenceStatus.WAITING, SequenceStatus.PREEMPTED}:
            raise ValueError("only waiting or preempted sequences can be enqueued")
        if any(s.seq_id == sequence.seq_id for s in (*self.waiting, *self.running)):
            raise ValueError(f"sequence {sequence.seq_id} is already scheduled")
        sequence.status = SequenceStatus.WAITING
        self.waiting.append(sequence)

    def _preempt_one(
        self, except_sequence: Sequence, protected_ids: set[int]
    ) -> Sequence | None:
        victim = next(
            (
                s
                for s in reversed(self.running)
                if s is not except_sequence and s.seq_id not in protected_ids
            ),
            None,
        )
        if victim is None:
            return None
        self.running.remove(victim)
        self.block_manager.free_sequence(victim.seq_id)
        victim.num_computed_tokens = 0
        victim.recompute_required = True
        victim.status = SequenceStatus.PREEMPTED
        self.waiting.appendleft(victim)
        return victim

    def _ensure_capacity(
        self,
        sequence: Sequence,
        required_tokens: int,
        preempted: list[Sequence],
        protected_ids: set[int],
    ) -> bool:
        while not self.block_manager.ensure_capacity(sequence.seq_id, required_tokens):
            victim = self._preempt_one(sequence, protected_ids)
            if victim is None:
                return False
            preempted.append(victim)
        return True

    def schedule(self) -> SchedulerOutput:
        budget = self.config.max_batch_tokens
        scheduled: list[ScheduledSequence] = []
        preempted: list[Sequence] = []
        protected_ids: set[int] = set()

        for sequence in list(self.running):
            if sequence not in self.running:
                continue
            if budget == 0 or len(scheduled) >= self.config.max_num_seqs:
                break
            if sequence.is_finished:
                continue
            prefill_length = (
                len(sequence.token_ids)
                if sequence.recompute_required
                else len(sequence.prompt_token_ids)
            )
            if sequence.num_computed_tokens < prefill_length:
                chunk = min(prefill_length - sequence.num_computed_tokens, budget)
                is_prefill = True
                start = sequence.num_computed_tokens
                tokens = sequence.token_ids[start : start + chunk]
                position = start
            else:
                chunk = 1
                is_prefill = False
                tokens = [sequence.token_ids[-1]]
                position = sequence.num_computed_tokens
            if not self._ensure_capacity(
                sequence, position + chunk, preempted, protected_ids
            ):
                continue
            scheduled.append(ScheduledSequence(sequence, tokens, is_prefill, position))
            protected_ids.add(sequence.seq_id)
            sequence.num_computed_tokens += chunk
            if sequence.recompute_required and sequence.num_computed_tokens == prefill_length:
                sequence.recompute_required = False
            budget -= chunk

        while (
            self.waiting
            and budget > 0
            and len(self.running) < self.config.max_num_seqs
        ):
            sequence = self.waiting[0]
            if sequence.is_finished:
                self.waiting.popleft()
                sequence.status = SequenceStatus.FINISHED
                self.block_manager.free_sequence(sequence.seq_id)
                continue
            context = sequence.token_ids
            remaining = len(context) - sequence.num_computed_tokens
            chunk = min(remaining, budget)
            if chunk <= 0:
                self.waiting.popleft()
                sequence.status = SequenceStatus.RUNNING
                self.running.append(sequence)
                continue
            position = sequence.num_computed_tokens
            if not self._ensure_capacity(
                sequence, position + chunk, preempted, protected_ids
            ):
                if not scheduled:
                    raise RuntimeError(
                        "KV cache has no free blocks for the next scheduled token; "
                        "reduce max_model_len or increase the KV-cache block count"
                    )
                break
            self.waiting.popleft()
            sequence.status = SequenceStatus.RUNNING
            self.running.append(sequence)
            scheduled.append(
                ScheduledSequence(
                    sequence,
                    context[position : position + chunk],
                    True,
                    position,
                )
            )
            protected_ids.add(sequence.seq_id)
            sequence.num_computed_tokens += chunk
            if sequence.recompute_required and sequence.num_computed_tokens == len(context):
                sequence.recompute_required = False
            budget -= chunk

        if not scheduled and (self.running or self.waiting):
            raise RuntimeError(
                "scheduler cannot make progress with the current KV-cache capacity"
            )
        return SchedulerOutput(scheduled, preempted)

    def finish_sequence(self, sequence: Sequence) -> None:
        if sequence in self.running:
            self.running.remove(sequence)
        try:
            self.waiting.remove(sequence)
        except ValueError:
            pass
        sequence.status = SequenceStatus.FINISHED
        self.block_manager.free_sequence(sequence.seq_id)
