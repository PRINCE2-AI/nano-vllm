from dataclasses import dataclass


@dataclass(frozen=True)
class ModelInput:
    seq_id: int
    token_ids: list[int]
    block_table: list[int]
    is_prefill: bool
    position: int
