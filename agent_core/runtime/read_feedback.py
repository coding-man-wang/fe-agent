"""Bounded failure data for the trusted committed-source read tool.

An ordinary dict with success=False is NOT this protocol. The dispatcher
never forwards arbitrary failure payloads or exception text. Only host code
may construct this typed result; the session checks catalog authorization
before supplying a path. No tool call is executed by a feedback object.
"""
from dataclasses import dataclass
from enum import Enum


class ReadFailureCode(str, Enum):
    NOT_ADMITTED = "read_not_admitted"
    OUTSIDE_CATALOG = "read_outside_catalog"
    UNSAFE_PATH = "read_unsafe_path"
    ADMISSION_EXHAUSTED = "read_admission_budget_exhausted"
    EMPTY_RANGE = "read_range_empty"
    EVIDENCE_EXHAUSTED = "evidence_or_output_budget_exhausted"


@dataclass(frozen=True)
class ReadFailure:
    code: ReadFailureCode
    # Only the already-authorized catalog path may be echoed for admission.
    path: str | None = None
    line_count: int | None = None

    def __post_init__(self):
        if not isinstance(self.code, ReadFailureCode):
            raise ValueError("invalid read failure code")
        if self.code is ReadFailureCode.NOT_ADMITTED:
            path = self.path
            if (not isinstance(path, str) or not 1 <= len(path) <= 300
                    or any(c in path for c in '\\:<>"|?*')
                    or any(ord(c) < 32 or ord(c) == 127 for c in path)
                    or any(p in ('', '.', '..') for p in path.split('/'))):
                raise ValueError("invalid recovery path")
        elif self.path is not None:
            raise ValueError("unexpected recovery path")
        if self.code is ReadFailureCode.EMPTY_RANGE:
            if type(self.line_count) is not int or self.line_count < 0:
                raise ValueError("invalid file line count")
        elif self.line_count is not None:
            raise ValueError("unexpected file line count")

    def payload(self) -> dict:
        data = {"read_status": "rejected", "retryable": False}
        if self.code is ReadFailureCode.NOT_ADMITTED:
            data.update(path=self.path, retryable=True,
                        message="File is in the authorized catalog but not admitted. Use retrieve_evidence with an existing relevant criterion_id before read_file. Do not repeat the read until admitted.")
            if len(self.path) <= 240:
                data["next_action"] = {"tool": "retrieve_evidence",
                                       "arguments_hint": {"strategy": "path", "query": self.path, "read_if_unique": True}}
            else:
                data["message"] += " Use a shorter relevant symbol or basename to locate the exact path; query limit is 240 characters."
        elif self.code is ReadFailureCode.OUTSIDE_CATALOG:
            data["message"] = "Path is not available in the authorized catalog. Do not retry this path or infer whether it exists elsewhere. Report a gap if necessary."
        elif self.code is ReadFailureCode.UNSAFE_PATH:
            data["message"] = "Only safe repository-relative paths from admitted candidates are accepted. Do not retry the rejected path."
        elif self.code is ReadFailureCode.ADMISSION_EXHAUSTED:
            data["message"] = "File admission budget exhausted. Reuse admitted evidence; do not retry admission for this file."
        elif self.code is ReadFailureCode.EMPTY_RANGE:
            data.update(file_line_count=self.line_count, retryable=self.line_count > 0,
                        message="Read range has no source lines. Choose valid numbered lines within this file if nonempty.")
        elif self.code is ReadFailureCode.EVIDENCE_EXHAUSTED:
            data["message"] = "No additional complete source line fits the current evidence or tool-output budget. Reuse received evidence or report a gap."
        return data
