"""Experimental paired T4 measurement; this does not modify the engine.

Packed tensors duplicate weights and need extra GPU memory. A generated-token
mismatch means this optimization must not be treated as equivalent.
"""
import argparse
import json
import statistics
import time
import types

import torch
import torch.nn.functional as F

from nanovllm.config import EngineConfig
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sequence import SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    engine = LLMEngine(EngineConfig(model=args.model, device='cuda', dtype='float16',
                                    max_num_seqs=8, max_batch_tokens=128,
                                    max_model_len=256, gpu_memory_utilization=0.50))
    ids = engine.model_runner.tokenizer.encode('Explain paged attention briefly.')
    layers = engine.model_runner.model.model.layers
    original = []
    with torch.inference_mode():
        for layer in layers:
            a, m = layer.self_attn, layer.mlp
            a.packed_w = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight])
            a.packed_b = torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias])
            m.packed_w = torch.cat([m.gate_proj.weight, m.up_proj.weight])
            original.append((a.project, m.forward))

    def project(self, x, positions):
        n, kv, d = self.num_heads, self.num_kv_heads, self.head_dim
        q, k, v = F.linear(x, self.packed_w, self.packed_b).split([n*d, kv*d, kv*d], dim=-1)
        q, k, v = q.view(-1, n, d), k.view(-1, kv, d), v.view(-1, kv, d)
        return self._apply_rope(q, positions), self._apply_rope(k, positions), v

    def mlp(self, x):
        gate, up = F.linear(x, self.packed_w).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)

    def select(packed):
        for layer, (attention, feed_forward) in zip(layers, original):
            layer.self_attn.project = types.MethodType(project, layer.self_attn) if packed else attention
            layer.mlp.forward = types.MethodType(mlp, layer.mlp) if packed else feed_forward

    def generate(batch):
        sequences = [engine.add_request(ids, SamplingParams(temperature=0, max_tokens=16))
                     for _ in range(batch)]
        while not all(sequence.is_finished for sequence in sequences):
            engine.step()
        if engine.block_manager.num_used_blocks:
            raise RuntimeError('KV blocks were not released')
        return [sequence.output_token_ids for sequence in sequences]

    for batch in (1, 8):
        times = {'baseline': [], 'packed': []}
        outputs = {'baseline': [], 'packed': []}
        for flag in (False, True):
            select(flag)
            generate(batch)
        for repeat in range(args.repeats):
            order = [('baseline', False), ('packed', True)]
            for name, flag in order if repeat % 2 == 0 else reversed(order):
                select(flag)
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = generate(batch)
                torch.cuda.synchronize()
                times[name].append(time.perf_counter() - start)
                outputs[name].append(result)
        print(json.dumps({'batch': batch, 'seconds': times,
                          'baseline_tok_s': batch*16/statistics.mean(times['baseline']),
                          'packed_tok_s': batch*16/statistics.mean(times['packed']),
                          'matches_all': all(a == b for a, b in zip(outputs['baseline'], outputs['packed']))}),
              flush=True)


if __name__ == '__main__':
    main()
