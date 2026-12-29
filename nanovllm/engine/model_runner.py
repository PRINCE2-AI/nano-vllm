import math
from pathlib import Path

import torch

from nanovllm.config import EngineConfig
from nanovllm.core.block_manager import BlockManager
from nanovllm.core.scheduler import ScheduledSequence
from nanovllm.engine.kv_cache import PagedKVCache
from nanovllm.engine.types import ModelInput
from nanovllm.model.qwen2 import Qwen2ForCausalLM
from nanovllm.model.weight_loader import load_safetensors_weights


class ModelRunner:
    def __init__(self, config: EngineConfig) -> None:
        try:
            from transformers import AutoConfig, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "transformers is required to load a model; install requirements.txt"
            ) from error

        model_id = config.model
        self.hf_config = AutoConfig.from_pretrained(
            model_id, trust_remote_code=config.trust_remote_code
        )
        if getattr(self.hf_config, "model_type", None) != "qwen2":
            raise ValueError(
                f"Only Qwen2-compatible checkpoints are supported, got "
                f"{getattr(self.hf_config, 'model_type', None)!r}"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=config.trust_remote_code
        )
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA-enabled PyTorch device is available")
        self.device = torch.device(config.device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(f"CUDA device {config.device!r} is not available")
            properties = torch.cuda.get_device_properties(self.device)
            if properties.major < 7 or (properties.major == 7 and properties.minor < 5):
                raise RuntimeError("This implementation requires a Turing-class (sm_75) or newer GPU")
            if config.dtype == "float16":
                self.dtype = torch.float16
            else:
                self.dtype = torch.float32
        else:
            self.dtype = torch.float16 if config.dtype == "float16" else torch.float32

        model_dir = Path(model_id).expanduser()
        if model_dir.exists():
            weight_path = model_dir
        else:
            try:
                from huggingface_hub import snapshot_download
            except ImportError as error:
                raise RuntimeError(
                    "huggingface_hub is required to download model checkpoints"
                ) from error
            weight_path = Path(snapshot_download(repo_id=model_id))
        self.model = Qwen2ForCausalLM(self.hf_config)
        load_safetensors_weights(self.model, weight_path)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()

        dims = self.model.dims
        bytes_per_block = (
            2
            * dims.num_hidden_layers
            * dims.num_key_value_heads
            * config.block_size
            * (dims.hidden_size // dims.num_attention_heads)
            * torch.empty((), dtype=self.dtype).element_size()
        )
        if self.device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
            num_blocks = int(free_bytes * config.gpu_memory_utilization / bytes_per_block)
            if num_blocks < 1:
                raise RuntimeError("Not enough free GPU memory for even one KV-cache block")
        else:
            num_blocks = (
                config.max_num_seqs
                * math.ceil(config.max_model_len / config.block_size)
            )
        self.kv_cache = PagedKVCache(
            dims.num_hidden_layers,
            num_blocks,
            dims.num_key_value_heads,
            config.block_size,
            dims.hidden_size // dims.num_attention_heads,
            device=self.device,
            dtype=self.dtype,
        )
        self.num_blocks = num_blocks

    @torch.inference_mode()
    def run(
        self, scheduled: list[ScheduledSequence], block_manager: BlockManager
    ) -> list[torch.Tensor]:
        for item in scheduled:
            first = item.position // self.kv_cache.block_size
            last = (item.position + len(item.token_ids) - 1) // self.kv_cache.block_size
            for logical_block in range(first, last + 1):
                block_manager.make_writable(
                    item.sequence.seq_id, logical_block, self.kv_cache.copy_block
                )
        inputs = [
            ModelInput(
                seq_id=item.sequence.seq_id,
                token_ids=item.token_ids,
                block_table=block_manager.get_block_table(item.sequence.seq_id),
                is_prefill=item.is_prefill,
                position=item.position,
            )
            for item in scheduled
        ]
        return self.model(inputs, self.kv_cache)
