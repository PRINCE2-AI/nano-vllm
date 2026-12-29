from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional, Sequence as TypingSequence


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    PREEMPTED = auto()
    FINISHED = auto()


LogitProcessor = Callable[[object, "Sequence"], object]


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    max_tokens: int = 128
    stop_token_ids: TypingSequence[int] = ()
    logit_processors: TypingSequence[LogitProcessor] = ()

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError("top_k must be non-negative and top_p must be in (0, 1]")
        if self.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")


@dataclass
class Sequence:
    seq_id: int
    prompt_token_ids: list[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    output_token_ids: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    status: SequenceStatus = SequenceStatus.WAITING
    recompute_required: bool = False

    def __post_init__(self) -> None:
        if not self.prompt_token_ids:
            raise ValueError("prompt_token_ids must not be empty")
        if len(self.prompt_token_ids) + self.sampling_params.max_tokens < 1:
            raise ValueError("sequence must contain at least one token")

    @property
    def token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def is_finished(self) -> bool:
        params = self.sampling_params
        return (
            self.status is SequenceStatus.FINISHED
            or len(self.output_token_ids) >= params.max_tokens
            or bool(self.output_token_ids and self.output_token_ids[-1] in params.stop_token_ids)
        )

    def append_token(self, token_id: int) -> None:
        if self.is_finished:
            raise RuntimeError(f"sequence {self.seq_id} is already finished")
        self.output_token_ids.append(int(token_id))
        if self.is_finished:
            self.status = SequenceStatus.FINISHED
