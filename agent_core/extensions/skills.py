from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from .common import Audit, ExtensionError, digest, identifier, read_limited, safe_file, encode


class _Loader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ExtensionError('yaml_alias_denied')
        return super().compose_node(parent, index)
    def construct_mapping(self, node, deep=False):
        pairs = self.construct_pairs(node, deep=deep)
        result = {}
        for key, value in pairs:
            if not isinstance(key, str) or key in result:
                raise ExtensionError('invalid_skill_metadata_key')
            result[key] = value
        return result


class SkillMetadata(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    name: str
    description: str = Field(min_length=1, max_length=1024)
    license: str | None = Field(default=None, max_length=1024)
    compatibility: str | None = Field(default=None, min_length=1, max_length=500)
    metadata: dict[str, str] = Field(default_factory=dict, max_length=32)
    allowed_tools: str | None = Field(default=None, alias="allowed-tools", max_length=2048)
    keywords: list[str] = Field(default_factory=list, max_length=32)
    references: list[str] = Field(default_factory=list, max_length=16)

    @field_validator('name')
    @classmethod
    def name_valid(cls, value):
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?", value) or "--" in value:
            raise ValueError("invalid skill name")
        return value

    @field_validator('description')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('blank skill description')
        return value

    @field_validator('keywords', 'references')
    @classmethod
    def items_valid(cls, values):
        if len(set(values)) != len(values) or any(not x.strip() or len(x)>160 for x in values):
            raise ValueError('invalid metadata list')
        return values


@dataclass(frozen=True)
class SkillEntry:
    metadata: SkillMetadata
    sha256: str
    reference_hashes: dict[str, str]


class SkillRegistry:
    def __init__(self, root: Path, allowed: list[str], audit: Audit, *, max_file_bytes=12000, max_payload_bytes=10000):
        self.root = root.resolve(strict=True)
        self.audit = audit
        self.max_file_bytes = max_file_bytes
        self.max_payload_bytes = max_payload_bytes
        self.entries: dict[str, SkillEntry] = {}
        self.selected: frozenset[str] = frozenset()
        self.loaded: set[str] = set()
        self._selection_done = False
        if len(set(allowed)) != len(allowed) or len(allowed)>64:
            raise ExtensionError('invalid_skill_allowlist')
        for name in allowed:
            identifier(name)
            raw = read_limited(safe_file(self.root, f'{name}/SKILL.md'), max_file_bytes)
            meta, _ = self._parse(raw)
            if meta.name != name:
                raise ExtensionError('skill_name_mismatch')
            refs = {}
            for ref in meta.references:
                if not ref.startswith('references/') or not ref.endswith(('.md', '.txt')):
                    raise ExtensionError('reference_type_denied')
                refs[ref] = digest(read_limited(safe_file(self.root, f'{name}/{ref}'), max_file_bytes))
            self.entries[name] = SkillEntry(meta, digest(raw), refs)
        audit.record('skills_discovered', count=len(self.entries))

    @staticmethod
    def _parse(raw: bytes):
        text = raw.decode('utf-8-sig').replace('\r\n','\n')
        if not text.startswith('---\n'):
            raise ExtensionError('skill_frontmatter_required')
        head, sep, body = text[4:].partition('\n---\n')
        if not sep or len(head.encode())>8192 or not body.strip():
            raise ExtensionError('invalid_skill_document')
        return SkillMetadata.model_validate(yaml.load(head, Loader=_Loader)), body

    def select(self, task: str, top_k: int=2):
        if self._selection_done or not 1<=top_k<=8:
            raise ExtensionError('invalid_skill_selection')
        query = task.casefold()
        scored = []
        for name, entry in self.entries.items():
            matches = [k for k in entry.metadata.keywords if (re.search(r'(?<![a-z0-9_])'+re.escape(k.casefold())+r'(?![a-z0-9_])', query) if k.isascii() else k.casefold() in query)]
            if matches:
                scored.append((len(matches), name))
        names = [name for _,name in sorted(scored,key=lambda x:(-x[0],x[1]))[:top_k]]
        self.selected = frozenset(names)
        self._selection_done = True
        self.audit.record('skills_selected', names=names)
        return [{'name':n,'description':self.entries[n].metadata.description} for n in names]

    def load(self, name: str):
        if name not in self.selected:
            raise ExtensionError('skill_not_selected')
        entry = self.entries[name]
        raw = read_limited(safe_file(self.root,f'{name}/SKILL.md'), self.max_file_bytes)
        if digest(raw)!=entry.sha256:
            raise ExtensionError('skill_changed')
        _,body = self._parse(raw)
        result={'source':'skill','name':name,'sha256':entry.sha256,'body':body,'references':list(entry.reference_hashes)}
        if len(encode(result))>self.max_payload_bytes: raise ExtensionError('skill_output_too_large')
        self.loaded.add(name)
        self.audit.record('skill_loaded', name=name, sha256=entry.sha256, bytes=len(raw))
        return result

    def reference(self, name: str, path: str):
        if name not in self.loaded or path not in self.entries[name].reference_hashes:
            raise ExtensionError('reference_not_allowed')
        raw = read_limited(safe_file(self.root,f'{name}/{path}'), self.max_file_bytes)
        sha = digest(raw)
        if sha!=self.entries[name].reference_hashes[path]:
            raise ExtensionError('reference_changed')
        self.audit.record('skill_reference_loaded', name=name, sha256=sha, bytes=len(raw))
        return {'source':'skill_reference','name':name,'path':path,'sha256':sha,'text':raw.decode('utf-8')}
