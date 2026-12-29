import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _rms_norm_kernel(X, W, Y, WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        columns = tl.arange(0, BLOCK)
        values = tl.load(X + row * WIDTH + columns, columns < WIDTH, other=0).to(tl.float32)
        weights = tl.load(W + columns, columns < WIDTH, other=0).to(tl.float32)
        mean_square = tl.sum(values * values, axis=0) / WIDTH
        normalized = values * tl.rsqrt(mean_square + EPS) * weights
        tl.store(Y + row * WIDTH + columns, normalized, columns < WIDTH)


def rms_norm(values: Tensor, weight: Tensor, eps: float) -> Tensor:
    if values.shape[-1] != weight.numel():
        raise ValueError("RMSNorm weight width must match the input's final dimension")
    shape = values.shape
    flat = values.contiguous().view(-1, shape[-1])
    output = torch.empty_like(flat)
    if triton is not None and flat.is_cuda:
        block = triton.next_power_of_2(flat.shape[-1])
        _rms_norm_kernel[(flat.shape[0],)](
            flat, weight, output, flat.shape[-1], eps, block
        )
    else:
        normalized = flat.float() * torch.rsqrt(
            flat.float().pow(2).mean(dim=-1, keepdim=True) + eps
        )
        output.copy_((normalized * weight.float()).to(flat.dtype))
    return output.view(shape)
