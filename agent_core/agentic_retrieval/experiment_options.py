"""Explicit replay-only experimental controls; default preserves scheduling."""
from math import ceil
from typing import Literal
from pydantic import Field
from .contracts import Contract


class ExperimentOptions(Contract):
    final_reasoning_effort: Literal['low', 'medium', 'high'] | None = None
    estimation_mode: Literal['legacy', 'calibrated'] = 'legacy'

    contract_repair: bool = Field(default=False, strict=True)
    adaptive_exploration_output: bool = False
    history_mode: Literal['legacy', 'projected'] = 'legacy'
    # Explicit host opt-in. The frozen RuntimeConfig remains the reserve.
    finalization_output_ceiling: int | None = Field(default=None, ge=16, le=12288, strict=True)

    def finalization_limit(self, reserve: int, *, usage_complete: bool) -> int:
        if self.finalization_output_ceiling is None or not usage_complete:
            return reserve
        if self.finalization_output_ceiling < reserve:
            raise ValueError('finalization ceiling cannot be below frozen reserve')
        return self.finalization_output_ceiling

    def minimum_exploration_output(self, limit: int) -> int:
        # Opt-in: don't force finalization merely because the full exploration
        # cap cannot fit. Reserve at least 512 output tokens (or configured cap).
        return min(limit, 512) if self.adaptive_exploration_output else limit

    def input_ratio(self, observed_ratio: float = 0.0) -> float:
        # No relaxation until actual provider input usage is available.
        # Experimental heuristic, not a hard provider-side token limit.
        floor = 0.30 if self.estimation_mode == 'legacy' or observed_ratio <= 0 else 0.25
        return max(floor, observed_ratio * 1.12)

    def estimate(self, size: int, observed_ratio: float = 0.0) -> int:
        return ceil(size * self.input_ratio(observed_ratio)) + 128
