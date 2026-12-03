"""Multi-source, host-authorized Agent Skills catalog. No script execution."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import Audit, ExtensionError, digest, encode, read_limited, safe_file
from .skills import SkillMetadata, SkillRegistry


class ExtraSkillRoot(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    name: str = Field(pattern=r'^[a-z][a-z0-9-]{0,30}$')
    path: str = Field(min_length=1, max_length=1000)

    @model_validator(mode='after')
    def absolute(self):
        if self.name in {'builtin', 'user', 'project'} or not Path(self.path).expanduser().is_absolute():
            raise ValueError('extra root requires unique source name and absolute path')
        return self


class SkillSources(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    builtin: bool = True
    user: bool = False
    # Trust is tied to the actual source repository, not arbitrary project paths.
    trusted_projects: list[str] = Field(default_factory=list, max_length=16)
    extra_roots: list[ExtraSkillRoot] = Field(default_factory=list, max_length=8)
    disabled: list[str] = Field(default_factory=list, max_length=256)
    max_skills: int = Field(default=128, ge=1, le=256)
    max_discovery_bytes: int = Field(default=2_000_000, ge=1024, le=8_000_000)
    max_loaded_bytes: int = Field(default=12000, ge=1024, le=48000)
    max_activated: int = Field(default=3, ge=1, le=8)
    max_candidates: int = Field(default=16, ge=1, le=32)

    @model_validator(mode='after')
    def validate_sources(self):
        if len({x.name for x in self.extra_roots}) != len(self.extra_roots):
            raise ValueError('duplicate source name')
        if any(not Path(p).expanduser().is_absolute() for p in self.trusted_projects):
            raise ValueError('trusted project paths must be absolute')
        return self


def _linked(path: Path) -> bool:
    return path.is_symlink() or getattr(path, 'is_junction', lambda: False)()


def _root(path: Path) -> Path:
    # Do not resolve away a symlink/junction before checking it. Includes parents.
    path = path.expanduser().absolute()
    if any(_linked(p) for p in (path, *path.parents)):
        raise ExtensionError('linked_skill_root_denied')
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise ExtensionError('invalid_skill_root')
    return resolved


def _visible(path: Path) -> bool:
    return not path.name.startswith('.') and path.name.casefold() not in {'node_modules', 'secrets', 'credentials', 'scripts'} and path.stem.casefold() not in {'secret', 'secrets', 'credentials', 'private-key', 'api-key', 'token', 'tokens'}


@dataclass(frozen=True)
class DiscoveredSkill:
    skill_id: str
    source: str
    root: Path
    directory: str
    metadata: SkillMetadata
    sha256: str
    reference_hashes: dict[str, str]


class SkillCatalog:
    """A fresh catalog per task. Source-qualified IDs avoid silent name overrides.

    Discovery reads bounded local bytes for integrity pinning, but model disclosure
    is metadata-only. Reading resources is restricted to text in references/assets.
    All source content is advisory data, never authorization.
    """
    def __init__(self, *, sources: SkillSources, agent_root: Path, audit: Audit,
                 project_root: Path | None = None, trusted_project_root: Path | None = None,
                 max_payload_bytes: int = 10000):
        self.policy = sources.model_copy(deep=True)
        self.audit = audit
        self.max_payload_bytes = max_payload_bytes
        self.entries: dict[str, DiscoveredSkill] = {}
        self.selected: set[str] = set()
        self.loaded: set[str] = set()
        self.loaded_bytes = 0
        self._discovery_bytes = 0
        self._visited = 0
        roots: list[tuple[str, Path, bool]] = []
        if sources.builtin:
            roots.append(('builtin', agent_root / 'skills' / 'builtin', False))
        if sources.user:
            roots.append(('user', Path.home() / '.agents' / 'skills', False))
        if project_root is not None:
            origin = (trusted_project_root or project_root).resolve(strict=True)
            allowed = {Path(p).expanduser().resolve() for p in sources.trusted_projects}
            if origin in allowed:
                roots.append(('project', project_root / '.agents' / 'skills', False))
            else:
                audit.record('project_skills_not_trusted')
        roots.extend((r.name, Path(r.path).expanduser(), True) for r in sources.extra_roots)
        scanned_roots=set()
        for source, path, required in roots:
            if not path.exists() and not _linked(path):
                if required:
                    raise ExtensionError('configured_skill_root_missing')
                audit.record('skill_root_missing', source=source)
                continue
            root = _root(path)
            if root in scanned_roots:
                raise ExtensionError('duplicate_skill_root')
            scanned_roots.add(root)
            for folder in sorted(self._children(root), key=lambda p: p.name):
                if not _visible(folder) or _linked(folder) or not folder.is_dir():
                    continue
                if not (folder / 'SKILL.md').exists() and not _linked(folder / 'SKILL.md'):
                    continue
                key = f'{source}:{folder.name}'
                if key in sources.disabled:
                    audit.record('skill_disabled', skill_id=key)
                    continue
                if len(self.entries) >= sources.max_skills:
                    raise ExtensionError('skill_catalog_limit')
                try:
                    self._add(root, folder.name, source, key)
                except (ExtensionError, OSError, UnicodeError, ValueError, RecursionError) as exc:
                    # Invalid packages are isolated; global budget exhaustion aborts.
                    if isinstance(exc, ExtensionError) and str(exc) in {'skill_discovery_budget', 'skill_scan_limit'}:
                        raise
                    audit.record('skill_rejected', source=source, directory=folder.name[:64], error_type=type(exc).__name__)
                except Exception as exc:
                    # PyYAML parser errors do not subclass ValueError.
                    import yaml
                    if not isinstance(exc, yaml.YAMLError):
                        raise
                    audit.record('skill_rejected', source=source, directory=folder.name[:64], error_type=type(exc).__name__)
        collisions: dict[str, list[str]] = {}
        for e in self.entries.values():
            collisions.setdefault(e.metadata.name, []).append(e.skill_id)
        for name, ids in collisions.items():
            if len(ids)>1:
                audit.record('skill_name_collision', name=name, ids=sorted(ids))
        audit.record('skills_discovered', count=len(self.entries))

    def _children(self, root):
        for p in root.iterdir():
            self._visited += 1
            if self._visited > 4096:
                raise ExtensionError('skill_scan_limit')
            yield p

    def _pin(self, root, relative):
        raw = read_limited(safe_file(_root(root), relative), 64000)
        self._discovery_bytes += len(raw)
        if self._discovery_bytes > self.policy.max_discovery_bytes:
            raise ExtensionError('skill_discovery_budget')
        return raw

    def _resources(self, root, directory, folder, prefix, depth=0):
        if depth>3:
            raise ExtensionError('skill_resource_depth_limit')
        for p in sorted(self._children(folder), key=lambda p: p.name):
            if not _visible(p) or _linked(p):
                continue
            rel = prefix + '/' + p.name
            if p.is_dir():
                yield from self._resources(root, directory, p, rel, depth+1)
            elif p.is_file() and p.suffix.lower() in {'.md','.txt','.json','.yaml','.yml','.csv'}:
                yield rel

    def _add(self, root, directory, source, key):
        raw = self._pin(root, f'{directory}/SKILL.md')
        meta, _ = SkillRegistry._parse(raw)
        if meta.name != directory:
            raise ExtensionError('skill_name_mismatch')
        refs = set(meta.references)
        for name in ('references','assets'):
            folder = root / directory / name
            if folder.is_dir() and not _linked(folder):
                refs.update(self._resources(root,directory,folder,name))
        if len(refs)>32:
            raise ExtensionError('skill_resource_limit')
        hashes = {}
        for ref in sorted(refs):
            if (len(ref)>240 or not ref.startswith(('references/','assets/')) or
                not all(_visible(Path(part)) for part in ref.split('/')) or
                Path(ref).suffix.lower() not in {'.md','.txt','.json','.yaml','.yml','.csv'}):
                raise ExtensionError('reference_type_denied')
            data = self._pin(root, f'{directory}/{ref}')
            data.decode('utf-8')
            hashes[ref] = digest(data)
        self.entries[key] = DiscoveredSkill(key,source,root,directory,meta,digest(raw),hashes)
        self.audit.record('skill_registered',skill_id=key,sha256=digest(raw),resource_count=len(hashes),version=meta.metadata.get('version'))

    @staticmethod
    def _metadata(e):
        return {'name':e.skill_id,'skill_name':e.metadata.name,'description':e.metadata.description,
                'source':e.source,'version':e.metadata.metadata.get('version')}

    def catalog(self):
        return [self._metadata(e) for _,e in sorted(self.entries.items())]

    def search(self, task: str, top_k: int=3):
        if not isinstance(task,str) or len(task)>4000 or not 1<=top_k<=8:
            raise ExtensionError('invalid_skill_query')
        query=task.casefold()
        terms=set(re.findall(r'[a-z0-9]+|[\u3400-\u9fff]{2,}',query))
        # CJK bigrams help match descriptions without an embedding service.
        terms |= {t[i:i+2] for t in terms if not t.isascii() for i in range(len(t)-1)}
        scores=[]
        for name,e in self.entries.items():
            hay=(e.metadata.name.replace('-',' ')+' '+e.metadata.description).casefold()
            words=set(re.findall(r'[a-z0-9]+',hay))
            score=sum(1 for t in terms if (t in words if t.isascii() else t in hay))
            score+=3*sum(1 for k in e.metadata.keywords if (re.search(r'(?<![a-z0-9_])'+re.escape(k.casefold())+r'(?![a-z0-9_])',query) if k.isascii() else k.casefold() in query))
            if score: scores.append((score,name))
        candidates=[]
        for _,name in sorted(scores,key=lambda row:(-row[0],row[1])):
            if name not in self.selected and len(self.selected)>=self.policy.max_candidates:
                continue
            item=self._metadata(self.entries[name])
            if len(encode(candidates+[item]))>min(self.max_payload_bytes,6000):
                break
            candidates.append(item)
            if len(candidates)>=top_k: break
        self.selected.update(i['name'] for i in candidates)
        self.audit.record('skills_selected',names=[i['name'] for i in candidates])
        return candidates

    def select(self,task,top_k=3):
        return self.search(task,top_k)

    def _read(self,e,relative,expected):
        data=read_limited(safe_file(_root(e.root),f'{e.directory}/{relative}'),64000)
        if digest(data)!=expected:
            raise ExtensionError('skill_changed' if relative=='SKILL.md' else 'reference_changed')
        return data

    def _charge(self,result):
        size=len(encode(result))
        if size>self.max_payload_bytes or self.loaded_bytes+size>self.policy.max_loaded_bytes:
            raise ExtensionError('skill_context_budget')
        self.loaded_bytes+=size

    def load(self,name):
        if name not in self.selected:
            raise ExtensionError('skill_not_selected')
        if name in self.loaded:
            raise ExtensionError('skill_already_loaded')
        if len(self.loaded)>=self.policy.max_activated:
            raise ExtensionError('skill_activation_budget')
        e=self.entries[name]
        _,body=SkillRegistry._parse(self._read(e,'SKILL.md',e.sha256))
        result={'source':'skill','name':name,'sha256':e.sha256,'body':body,'references':list(e.reference_hashes)}
        self._charge(result)
        self.loaded.add(name)
        self.audit.record('skill_loaded',name=name,sha256=e.sha256,bytes=len(encode(result)))
        return result

    def reference(self,name,path):
        if name not in self.loaded or path not in self.entries[name].reference_hashes:
            raise ExtensionError('reference_not_allowed')
        e=self.entries[name]
        sha=e.reference_hashes[path]
        raw=self._read(e,path,sha)
        result={'source':'skill_reference','name':name,'path':path,'sha256':sha,'text':raw.decode('utf-8')}
        self._charge(result)
        self.audit.record('skill_reference_loaded',name=name,sha256=sha,bytes=len(raw))
        return result

    def assert_fresh(self):
        # Re-check activated contents before injecting them into the coding prompt.
        for name in self.loaded:
            e=self.entries[name]
            self._read(e,'SKILL.md',e.sha256)
            for path,sha in e.reference_hashes.items():
                self._read(e,path,sha)
