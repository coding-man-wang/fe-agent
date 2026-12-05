"""Bind CASE-016 to a clean benchmark checkout and generate an explicit external grant."""
from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True, encoding='utf-8').strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--harness-policy', type=Path, required=True)
    args = p.parse_args()
    repo = args.repo.resolve(strict=True)
    if git(repo, 'status', '--porcelain'):
        p.error('benchmark checkout must be clean')
    revision = git(repo, 'rev-parse', 'HEAD')
    common = Path(git(repo, 'rev-parse', '--path-format=absolute', '--git-common-dir')).resolve(strict=True)
    target = 'src/components/OrderStatusFilter.vue'
    if not (repo/'src/components').is_dir() or (repo/target).exists() or (repo/target).is_symlink():
        p.error('target baseline is invalid: create target must not exist')
    outputs = [args.policy.resolve(), args.harness_policy.resolve()]
    if outputs[0] == outputs[1] or any(x.exists() or x.is_relative_to(repo) or x.is_relative_to(common) for x in outputs):
        p.error('choose two different new policy paths outside the benchmark repository')
    case = Path(__file__).resolve().parents[1]/'benchmark/runnable/CASE-016.json'
    data = json.loads(case.read_text(encoding='utf-8'))
    data['base_commit_sha'] = revision
    production = {'schema_version':1,'repository_git_dir':str(common),'base_revision':revision,'allowed_paths':[target]}
    # Operator grant, independent of the hidden oracle. Interactive review remains mandatory.
    harness = {'schema_version':1,'case_id':'CASE-016','revision':revision,'approval_mode':'interactive',
               'approved_paths':[target,'src/views/OrdersView.vue','tests/unit/OrdersView.test.ts','tests/unit/OrderStatusFilter.test.ts','tests/unit/OrdersView.status.test.ts'],
               'protected_prefixes':['src/api','src/mocks','src/router','src/stores','src/types','src/components/UserFilters.vue','src/views/UsersView.vue','package.json','package-lock.json']}
    for path, value in zip(outputs, [production,harness]):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf-8') as stream:
            stream.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    case.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('CASE-016 revision:',revision)
    print('Production create policy:',outputs[0])
    print('Harness policy:',outputs[1])


if __name__ == '__main__':
    main()
