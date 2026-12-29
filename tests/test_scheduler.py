import unittest

from nanovllm.config import EngineConfig
from nanovllm.core.block_manager import BlockManager
from nanovllm.core.scheduler import Scheduler
from nanovllm.sequence import SamplingParams, Sequence, SequenceStatus


def make_scheduler(
    *, block_count: int = 16, block_size: int = 4, token_budget: int = 4
) -> Scheduler:
    config = EngineConfig(
        model="test-model",
        block_size=block_size,
        max_num_seqs=4,
        max_batch_tokens=token_budget,
    )
    return Scheduler(config, BlockManager(block_count, block_size))


class SchedulerTests(unittest.TestCase):
    def test_repeated_requests_release_all_blocks(self) -> None:
        scheduler = make_scheduler(block_count=16, block_size=4, token_budget=4)
        for batch in range(25):
            sequences = [Sequence(batch * 4 + i, [1, 2, 3, 4, 5]) for i in range(4)]
            for sequence in sequences:
                scheduler.add_sequence(sequence)
            while scheduler.waiting or scheduler.running:
                for item in scheduler.schedule().scheduled:
                    if item.sequence.num_computed_tokens == len(item.sequence.token_ids):
                        scheduler.finish_sequence(item.sequence)
            self.assertEqual(scheduler.block_manager.num_free_blocks, 16)

    def test_prefill_is_chunked_to_token_budget(self) -> None:
        scheduler = make_scheduler(token_budget=3)
        sequence = Sequence(1, [1, 2, 3, 4, 5])
        scheduler.add_sequence(sequence)
        first = scheduler.schedule().scheduled[0]
        self.assertEqual(first.token_ids, [1, 2, 3])
        second = scheduler.schedule().scheduled[0]
        self.assertEqual(second.token_ids, [4, 5])
        self.assertTrue(second.is_prefill)

    def test_decode_reserves_one_token_and_respects_sequence_budget(self) -> None:
        scheduler = make_scheduler(token_budget=4)
        sequences = [Sequence(i, [i]) for i in (1, 2, 3)]
        for sequence in sequences:
            scheduler.add_sequence(sequence)
        scheduler.schedule()
        scheduler.config = EngineConfig(
            model="test-model",
            block_size=4,
            max_num_seqs=4,
            max_batch_tokens=2,
        )
        for sequence in sequences:
            sequence.append_token(10)
        batch = scheduler.schedule().scheduled
        self.assertEqual(len(batch), 2)
        self.assertTrue(all(not item.is_prefill for item in batch))
        self.assertEqual([item.token_ids for item in batch], [[10], [10]])

    def test_preempts_and_requeues_when_kv_capacity_is_exhausted(self) -> None:
        scheduler = make_scheduler(block_count=2, block_size=2, token_budget=4)
        first = Sequence(1, [1, 2])
        second = Sequence(2, [3, 4])
        scheduler.add_sequence(first)
        scheduler.add_sequence(second)
        scheduler.schedule()
        first.append_token(5)
        second.append_token(6)
        third = Sequence(3, [7, 8])
        scheduler.add_sequence(third)
        result = scheduler.schedule()
        self.assertEqual(result.preempted, [second])
        self.assertIs(second.status, SequenceStatus.PREEMPTED)
        self.assertEqual([item.sequence for item in result.scheduled], [first])
        self.assertEqual(scheduler.block_manager.num_used_blocks, 2)


if __name__ == "__main__":
    unittest.main()
