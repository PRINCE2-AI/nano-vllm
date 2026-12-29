import json
from pathlib import Path

from safetensors import safe_open
from torch import nn


def load_safetensors_weights(model: nn.Module, model_path: str | Path) -> None:
    path = Path(model_path)
    if path.is_file():
        files = [path]
    else:
        index_path = path / "model.safetensors.index.json"
        if index_path.exists():
            with index_path.open("r", encoding="utf-8") as index_file:
                weight_map = json.load(index_file)["weight_map"]
            filenames = sorted(set(weight_map.values()))
            files = [path / filename for filename in filenames]
        else:
            files = sorted(path.glob("*.safetensors"))
    if not files or any(not filename.is_file() for filename in files):
        raise FileNotFoundError(f"No complete safetensors checkpoint found at {path}")

    expected = model.state_dict()
    loaded: set[str] = set()
    for filename in files:
        with safe_open(filename, framework="pt", device="cpu") as checkpoint:
            for key in checkpoint.keys():
                if key not in expected:
                    if ".rotary_emb.inv_freq" in key:
                        continue
                    raise ValueError(f"Unexpected checkpoint tensor: {key}")
                if key in loaded:
                    raise ValueError(f"Duplicate checkpoint tensor: {key}")
                tensor = checkpoint.get_tensor(key)
                if tensor.shape != expected[key].shape:
                    raise ValueError(
                        f"Shape mismatch for {key}: checkpoint {tuple(tensor.shape)}, "
                        f"model {tuple(expected[key].shape)}"
                    )
                expected[key].copy_(tensor)
                loaded.add(key)
    # Safetensors may store a shared parameter under just one of its names.
    aliases: dict[int, set[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), set()).add(name)
    for names in aliases.values():
        if names & loaded:
            loaded.update(names)
    missing = sorted(set(expected) - loaded)
    if missing:
        raise ValueError(f"Checkpoint is missing {len(missing)} model tensors: {missing[:8]}")
