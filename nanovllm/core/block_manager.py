from dataclasses import dataclass
from typing import Callable


@dataclass
class PhysicalBlock:
    block_id: int
    ref_count: int = 0


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.block_size = block_size
        self.blocks = [PhysicalBlock(i) for i in range(num_blocks)]
        self._free_ids = list(range(num_blocks - 1, -1, -1))
        self._tables: dict[int, list[int]] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_ids)

    @property
    def num_used_blocks(self) -> int:
        return len(self.blocks) - self.num_free_blocks

    @property
    def utilization(self) -> float:
        return self.num_used_blocks / len(self.blocks)

    def get_block_table(self, seq_id: int) -> list[int]:
        return list(self._tables.get(seq_id, ()))

    def can_allocate(self, seq_id: int, num_tokens: int) -> bool:
        if num_tokens < 0:
            raise ValueError("num_tokens must be non-negative")
        required = (num_tokens + self.block_size - 1) // self.block_size
        current = len(self._tables.get(seq_id, ()))
        return required - current <= self.num_free_blocks

    def ensure_capacity(self, seq_id: int, num_tokens: int) -> bool:
        if num_tokens < 0:
            raise ValueError("num_tokens must be non-negative")
        table = self._tables.setdefault(seq_id, [])
        required = (num_tokens + self.block_size - 1) // self.block_size
        missing = required - len(table)
        if missing <= 0:
            return True
        if missing > self.num_free_blocks:
            if not table:
                self._tables.pop(seq_id, None)
            return False
        for _ in range(missing):
            block_id = self._free_ids.pop()
            self.blocks[block_id].ref_count = 1
            table.append(block_id)
        return True

    def retain(self, block_id: int) -> None:
        block = self.blocks[block_id]
        if block.ref_count <= 0:
            raise ValueError(f"cannot retain free block {block_id}")
        block.ref_count += 1

    def free_sequence(self, seq_id: int) -> None:
        for block_id in self._tables.pop(seq_id, []):
            block = self.blocks[block_id]
            if block.ref_count <= 0:
                raise RuntimeError(f"block {block_id} has invalid ref_count")
            block.ref_count -= 1
            if block.ref_count == 0:
                self._free_ids.append(block_id)

    def fork_sequence(self, parent_seq_id: int, child_seq_id: int) -> None:
        if child_seq_id in self._tables:
            raise ValueError(f"sequence {child_seq_id} already owns a block table")
        parent = self._tables.get(parent_seq_id)
        if parent is None:
            raise ValueError(f"sequence {parent_seq_id} has no block table")
        self._tables[child_seq_id] = list(parent)
        for block_id in parent:
            self.retain(block_id)

    def make_writable(
        self,
        seq_id: int,
        logical_block: int,
        copy_block: Callable[[int, int], None],
    ) -> int:
        table = self._tables.get(seq_id)
        if table is None or logical_block < 0 or logical_block >= len(table):
            raise ValueError(f"sequence {seq_id} has no logical block {logical_block}")
        source_id = table[logical_block]
        source = self.blocks[source_id]
        if source.ref_count == 1:
            return source_id
        if not self._free_ids:
            raise RuntimeError("no free KV-cache block available for copy-on-write")
        target_id = self._free_ids.pop()
        try:
            copy_block(source_id, target_id)
        except Exception:
            self._free_ids.append(target_id)
            raise
        source.ref_count -= 1
        self.blocks[target_id].ref_count = 1
        table[logical_block] = target_id
        return target_id
