"""Replay trusted frozen investigation input, without invoking Harness writers."""
import argparse
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from agent_core.agentic_retrieval.catalog import ReadPolicy
from agent_core.agentic_retrieval.frozen_input import load_snapshot, outside, replay, write_new
from agent_core.llm.openai import OpenAILLM


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--allow-prefix', action='append', default=[])
    parser.add_argument('--allow-file', action='append', default=[])
    parser.add_argument('--group', action='append', choices=['D0','D1','D2'])
    parser.add_argument('--context-mode', choices=['legacy', 'compact'], default='legacy')
    parser.add_argument('--trials', type=int, default=1)
    args = parser.parse_args()
    output = outside(args.output, args.repo)
    if output.exists():
        parser.error('output already exists')
    frozen, digest = load_snapshot(args.snapshot, repo=args.repo)
    policy = ReadPolicy(allowed_prefixes=tuple(args.allow_prefix), allowed_paths=tuple(args.allow_file))
    load_dotenv()
    llm = OpenAILLM(model=os.environ['LLM_MODEL_ID'], apikey=os.environ['LLM_API_KEY'], base_url=os.environ['LLM_BASE_URL'])
    rows = await replay(frozen, repo=args.repo, policy=policy, llm=llm,
                        groups=tuple(args.group or ['D0','D1','D2']), trials=args.trials, context_mode=args.context_mode)
    write_new(output, {'snapshot_sha256': digest, 'context_mode': args.context_mode, 'runs': rows}, repo=args.repo)
    print(f'Report written: {output}')
    return 0 if all(row['artifact_ready'] for row in rows) else 2


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
