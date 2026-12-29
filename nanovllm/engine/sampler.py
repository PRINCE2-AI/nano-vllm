import torch
from torch import Tensor

from nanovllm.sequence import Sequence


def sample_token(logits: Tensor, sequence: Sequence) -> int:
    params = sequence.sampling_params
    processed = logits.clone()
    for processor in params.logit_processors:
        processed = processor(processed, sequence)
        if processed.shape != logits.shape:
            raise ValueError("logit processor must preserve the logits shape")
    if not torch.isfinite(processed).any():
        raise ValueError("sampling produced no finite logits")
    if params.temperature == 0:
        return int(torch.argmax(processed).item())

    processed = processed / params.temperature
    if params.top_k > 0 and params.top_k < processed.numel():
        threshold = torch.topk(processed, params.top_k).values[-1]
        processed = processed.masked_fill(processed < threshold, float("-inf"))
    if params.top_p < 1:
        sorted_logits, sorted_indices = torch.sort(processed, descending=True)
        probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probabilities, dim=-1)
        remove = cumulative - probabilities >= params.top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(processed, float("-inf"))
        processed = filtered.scatter(0, sorted_indices, sorted_logits)
    probabilities = torch.softmax(processed, dim=-1)
    if not torch.isfinite(probabilities).all() or probabilities.sum() <= 0:
        raise ValueError("sampling parameters or logit processors removed all valid tokens")
    return int(torch.multinomial(probabilities, num_samples=1).item())
