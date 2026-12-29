import argparse
import json
import time
import uuid
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from nanovllm.config import EngineConfig
from nanovllm.engine.llm_engine import AsyncLLMEngine, LLMEngine
from nanovllm.sequence import SamplingParams


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=128, ge=0)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    stream: bool = False


class IncrementalDecoder:
    """Hold incomplete byte sequences until the tokenizer can decode them."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.tokens: list[int] = []
        self.emitted = ""

    def push(self, token_id: int | None = None, *, final: bool = False) -> str:
        if token_id is not None:
            self.tokens.append(token_id)
        decoded = self.tokenizer.decode(
            self.tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        stable = decoded if final else decoded.rstrip("\ufffd")
        if not stable.startswith(self.emitted):
            raise RuntimeError("tokenizer revised previously streamed text")
        delta = stable[len(self.emitted):]
        self.emitted = stable
        return delta


def _prompt_token_ids(engine: AsyncLLMEngine, messages: list[ChatMessage]) -> list[int]:
    tokenizer = engine.engine.model_runner.tokenizer
    conversation = [message.dict() for message in messages]
    try:
        token_ids = tokenizer.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True
        )
    except (AttributeError, ValueError, TypeError):
        rendered = "\n".join(f"{message.role}: {message.content}" for message in messages)
        token_ids = tokenizer.encode(rendered, add_special_tokens=True)
    if isinstance(token_ids, Mapping):
        token_ids = token_ids["input_ids"]
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        if len(token_ids) != 1:
            raise HTTPException(status_code=400, detail="Expected a single chat prompt")
        token_ids = token_ids[0]
    if not token_ids:
        raise HTTPException(status_code=400, detail="The supplied messages produced an empty prompt")
    return list(token_ids)


def create_app(engine: AsyncLLMEngine) -> FastAPI:
    app = FastAPI(title="nano-vLLM", version="0.1.0")

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.engine.config.model,
                    "object": "model",
                    "owned_by": "nano-vllm",
                }
            ],
        }

    @app.get("/metrics")
    async def metrics() -> dict[str, int | float]:
        manager = engine.engine.block_manager
        scheduler = engine.engine.scheduler
        return {
            "kv_cache_blocks_total": len(manager.blocks),
            "kv_cache_blocks_used": manager.num_used_blocks,
            "kv_cache_blocks_free": manager.num_free_blocks,
            "kv_cache_utilization": manager.utilization,
            "running_sequences": len(scheduler.running),
            "waiting_sequences": len(scheduler.waiting),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> Any:
        model_name = request.model or engine.engine.config.model
        if model_name != engine.engine.config.model:
            raise HTTPException(status_code=404, detail=f"Unknown model: {model_name}")
        prompt = _prompt_token_ids(engine, request.messages)
        eos_id = engine.engine.model_runner.tokenizer.eos_token_id
        stop_ids = () if eos_id is None else (eos_id,)
        try:
            params = SamplingParams(
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                max_tokens=request.max_tokens,
                stop_token_ids=stop_ids,
            )
            if len(prompt) + params.max_tokens > engine.engine.config.max_model_len:
                raise ValueError(
                    f"prompt plus max_tokens exceeds max_model_len="
                    f"{engine.engine.config.max_model_len}"
                )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        tokenizer = engine.engine.model_runner.tokenizer
        if request.stream:
            async def stream_response():
                generated_count = 0
                decoder = IncrementalDecoder(tokenizer)
                async for token_id in engine.stream(prompt, params):
                    generated_count += 1
                    content = decoder.push(token_id)
                    if not content:
                        continue
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": content},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                tail = decoder.push(final=True)
                if tail:
                    chunk = {
                        "id": completion_id, "object": "chat.completion.chunk",
                        "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                ending = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": (
                                "length" if generated_count >= params.max_tokens else "stop"
                            ),
                        }
                    ],
                }
                yield f"data: {json.dumps(ending)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                stream_response(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            )

        generated: list[int] = []
        async for token_id in engine.stream(prompt, params):
            generated.append(token_id)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                    },
                    "finish_reason": (
                        "length" if len(generated) >= params.max_tokens else "stop"
                    ),
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": len(generated),
                "total_tokens": len(prompt) + len(generated),
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the nano-vLLM OpenAI-compatible API")
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local checkpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-batch-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    args = parser.parse_args()

    import uvicorn

    config = EngineConfig(
        model=args.model,
        block_size=args.block_size,
        max_num_seqs=args.max_num_seqs,
        max_batch_tokens=args.max_batch_tokens,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        device=args.device,
        dtype=args.dtype,
    )
    app = create_app(AsyncLLMEngine(LLMEngine(config)))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
