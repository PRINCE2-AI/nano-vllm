import unittest

from nanovllm.core.block_manager import BlockManager


class BlockManagerTests(unittest.TestCase):
    def test_capacity_allocation_and_release(self) -> None:
        manager = BlockManager(num_blocks=3, block_size=4)
        self.assertTrue(manager.ensure_capacity(1, 5))
        self.assertEqual(len(manager.get_block_table(1)), 2)
        self.assertEqual(manager.num_free_blocks, 1)
        manager.free_sequence(1)
        self.assertEqual(manager.num_free_blocks, 3)

    def test_failed_growth_does_not_partially_allocate(self) -> None:
        manager = BlockManager(num_blocks=2, block_size=4)
        self.assertTrue(manager.ensure_capacity(1, 4))
        original_table = manager.get_block_table(1)
        self.assertFalse(manager.ensure_capacity(1, 9))
        self.assertEqual(manager.get_block_table(1), original_table)
        self.assertEqual(manager.num_free_blocks, 1)

    def test_forked_blocks_are_freed_after_last_reference(self) -> None:
        manager = BlockManager(num_blocks=2, block_size=4)
        self.assertTrue(manager.ensure_capacity(1, 4))
        block_id = manager.get_block_table(1)[0]
        manager.fork_sequence(1, 2)
        manager.free_sequence(1)
        self.assertEqual(manager.blocks[block_id].ref_count, 1)
        self.assertEqual(manager.num_free_blocks, 1)
        manager.free_sequence(2)
        self.assertEqual(manager.blocks[block_id].ref_count, 0)
        self.assertEqual(manager.num_free_blocks, 2)

    def test_shared_block_is_copied_before_writing(self) -> None:
        manager = BlockManager(num_blocks=2, block_size=4)
        self.assertTrue(manager.ensure_capacity(1, 4))
        shared = manager.get_block_table(1)[0]
        manager.fork_sequence(1, 2)
        copied: list[tuple[int, int]] = []
        private = manager.make_writable(2, 0, lambda source, target: copied.append((source, target)))
        self.assertNotEqual(private, shared)
        self.assertEqual(copied, [(shared, private)])
        self.assertEqual(manager.blocks[shared].ref_count, 1)
        self.assertEqual(manager.blocks[private].ref_count, 1)


if __name__ == "__main__":
    unittest.main()
