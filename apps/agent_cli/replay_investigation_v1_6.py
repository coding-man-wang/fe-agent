"""Replay trusted frozen investigation input, without invoking Harness writers."""
import argparse
import asyncio
import os
from pathlib import Path

from agent_core.agentic_retrieval.catalog import ReadPolicy
from agent_core.agentic_retrieval.frozen_input import load_snapshot, outside, replay, write_new, derive_snapshot
from agent_core.agentic_retrieval.experiment_options import ExperimentOptions


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--allow-prefix', action='append', default=[])
    parser.add_argument('--allow-file', action='append', default=[])
    parser.add_argument('--group', action='append', choices=['D0','D1','D2'])
    parser.add_argument('--context-mode', choices=['legacy', 'compact'], default='legacy')
    parser.add_argument('--final-reasoning-effort', choices=['low', 'medium', 'high'])
    parser.add_argument('--estimation-mode', choices=['legacy', 'calibrated'], default='legacy')
    parser.add_argument('--adaptive-exploration-output', action='store_true')
    parser.add_argument('--history-mode', choices=['legacy', 'projected'], default='legacy')
    parser.add_argument('--finalization-output-ceiling', type=int, help='explicit final-only output ceiling; frozen reserve unchanged')
    parser.add_argument('--contract-repair', action='store_true', help='allow one tool-free bounded answer-link repair')
    parser.add_argument('--include-role-rationale', action='store_true', help='include model-generated rationale in local report (may be sensitive)')
    parser.add_argument('--derive-add-file', action='append', default=[], help='derive snapshot only; no model calls')
    parser.add_argument('--trials', type=int, default=1)
    args = parser.parse_args()
    output = outside(args.output, args.repo)
    if output.exists():
        parser.error('output already exists')
    policy = ReadPolicy(allowed_prefixes=tuple(args.allow_prefix), allowed_paths=tuple(args.allow_file))
    if args.derive_add_file:
        if args.group or args.trials != 1 or args.context_mode != 'legacy' or args.final_reasoning_effort or args.estimation_mode != 'legacy' or args.adaptive_exploration_output or args.history_mode != 'legacy' or args.finalization_output_ceiling is not None or args.include_role_rationale or args.contract_repair:
            parser.error('derivation cannot be combined with replay options')
        print(derive_snapshot(args.snapshot, output, repo=args.repo, policy=policy, extra_files=tuple(args.derive_add_file)))
        return 0
    options = ExperimentOptions(final_reasoning_effort=args.final_reasoning_effort, estimation_mode=args.estimation_mode,
                                adaptive_exploration_output=args.adaptive_exploration_output, history_mode=args.history_mode,
                                finalization_output_ceiling=args.finalization_output_ceiling, contract_repair=args.contract_repair)
    frozen, digest = load_snapshot(args.snapshot, repo=args.repo)
    options.finalization_limit(frozen.config.max_output_tokens, usage_complete=True)
    from dotenv import load_dotenv
    from agent_core.llm.openai import OpenAILLM
    load_dotenv()
    llm = OpenAILLM(model=os.environ['LLM_MODEL_ID'], apikey=os.environ['LLM_API_KEY'], base_url=os.environ['LLM_BASE_URL'])
    rows = await replay(frozen, repo=args.repo, policy=policy, llm=llm,
                        groups=tuple(args.group or ['D0','D1','D2']), trials=args.trials, context_mode=args.context_mode, experiment_options=options, include_role_rationale=args.include_role_rationale)
    write_new(output, {'snapshot_sha256': digest, 'context_mode': args.context_mode, 'experiment_options': options.model_dump(mode='json'), 'include_role_rationale': args.include_role_rationale, 'runs': rows}, repo=args.repo)
    print(f'Report written: {output}')
    return 0 if all(row['artifact_ready'] for row in rows) else 2


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
