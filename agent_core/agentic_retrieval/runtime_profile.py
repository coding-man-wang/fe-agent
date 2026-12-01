"""Host-owned investigation profiles; optimized scheduling is shadow-only."""
from dataclasses import dataclass
from typing import Literal

from .experiment_options import ExperimentOptions


@dataclass(frozen=True)
class RuntimeProfile:
    name: Literal['legacy', 'p1_optimized'] = 'legacy'

    def __post_init__(self):
        if self.name not in {'legacy', 'p1_optimized'}:
            raise ValueError('Unknown runtime profile')

    @classmethod
    def resolve(cls, name: str, *, mode: str):
        profile = cls(name.strip() or 'legacy')
        profile.validate_mode(mode)
        return profile

    def validate_mode(self, mode):
        if mode not in {'off', 'shadow', 'active'}:
            raise ValueError('Invalid investigation mode')
        if self.name != 'legacy' and mode != 'shadow':
            raise ValueError('Optimized runtime profile is shadow-only')

    @property
    def context_mode(self):
        return 'compact' if self.name == 'p1_optimized' else 'legacy'

    @property
    def experiment_options(self):
        if self.name == 'legacy':
            return ExperimentOptions()
        return ExperimentOptions(estimation_mode='calibrated', history_mode='projected',
                                 adaptive_exploration_output=True, final_reasoning_effort='low',
                                 finalization_output_ceiling=12288, contract_repair=True)

    def validate_config(self, config):
        options = self.experiment_options
        if options.history_mode == 'projected' and config.replay_reasoning:
            raise ValueError('Projected history is incompatible with provider reasoning replay')
        options.finalization_limit(config.max_output_tokens, usage_complete=True)

    def controller_kwargs(self):
        if self.name == 'legacy':
            return {}
        return {'context_mode': self.context_mode, 'experiment_options': self.experiment_options}

    def audit(self, config):
        self.validate_config(config)
        options = self.experiment_options
        return {'name': self.name, 'context_mode': self.context_mode,
                'experiment_options': options.model_dump(mode='json'),
                'max_total_tokens': config.max_total_tokens, 'max_steps': config.max_steps,
                'max_tool_calls': config.max_tool_calls,
                'finalization_output_reserve': config.max_output_tokens,
                'finalization_output_ceiling': options.finalization_limit(config.max_output_tokens, usage_complete=True)}
