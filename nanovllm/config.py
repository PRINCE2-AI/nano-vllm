from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EngineConfig:
    model: str
    block_size: int = 16
    max_num_seqs: int = 32
    max_batch_tokens: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.88
    device: str = "cuda"
    dtype: str = "float16"
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must be a non-empty model ID or path")
        if self.block_size <= 0 or self.max_num_seqs <= 0:
            raise ValueError("block_size and max_num_seqs must be positive")
        if self.max_batch_tokens <= 0 or self.max_model_len <= 0:
            raise ValueError("max_batch_tokens and max_model_len must be positive")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if self.dtype not in {"float16", "float32"}:
            raise ValueError("dtype must be 'float16' or 'float32'")

    @property
    def model_path(self) -> Path:
        return Path(self.model).expanduser()
