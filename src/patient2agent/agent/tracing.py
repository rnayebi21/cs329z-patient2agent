"""Local-only Agents SDK tracing (agent-plan §8 "Traces").

Traces are kept, but never exported over the network. Installing the router replaces
the SDK's default processor list, which would otherwise upload spans to OpenAI. Two
levels exist:

* ``structural`` (default): span tree, timings, agent/tool names, token usage, error
  class labels and harness verification counts. The SDK is run with
  ``trace_include_sensitive_data=False`` and every record is reduced to a whitelist,
  so no model input/output, tool argument or tool row can appear.
* ``full``: also model inputs/outputs and tool inputs/outputs. Synthetic runs may
  write anywhere. Real-data full traces are written only to ``P2A_TRACE_DIR``, which
  must be set and must lie outside any repository, with POSIX owner-only permissions.
  Full real-data persistence is refused on platforms where this permission mechanism
  is unavailable; synthetic and structural traces remain supported.
"""

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Literal

from agents import TracingProcessor, set_trace_processors, set_tracing_disabled
from pydantic import ConfigDict

from patient2agent.record.models import FrozenModel

TRACE_DIR_ENV = "P2A_TRACE_DIR"
_OWNER_ONLY_FILE_PERMISSIONS = os.name == "posix"
_STRUCTURAL_FIELDS = {
    "agent": ("name", "tools", "output_type", "handoffs"),
    "function": ("name",),
    "response": ("usage",),
    "generation": ("model", "usage"),
    "custom": ("name", "data"),
    "guardrail": ("name", "triggered"),
    "turn": ("turn", "agent_name"),
    "task": ("name",),
}


class TraceConfig(FrozenModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    level: Literal["structural", "full"] = "structural"
    # Structural traces may be written to any directory (e.g. a git-ignored runs/).
    # Full traces of real data ignore this and use P2A_TRACE_DIR (see module docs).
    directory: Path | None = None


def _repository_roots() -> list[Path]:
    roots = []
    for start in (Path.cwd().resolve(), Path(__file__).resolve()):
        for candidate in (start, *start.parents):
            if (candidate / ".git").exists() or (candidate / "pyproject.toml").exists():
                roots.append(candidate)
                break
    return roots


def resolve_trace_directory(config: TraceConfig, *, synthetic: bool) -> Path | None:
    """Return where to write, or raise if the policy forbids this configuration."""
    if config.level == "structural" or synthetic:
        return config.directory
    configured = os.environ.get(TRACE_DIR_ENV)
    if not configured:
        raise ValueError(f"full real-data traces require {TRACE_DIR_ENV} outside the repository")
    directory = Path(configured).expanduser().resolve()
    if any(directory == root or root in directory.parents for root in _repository_roots()):
        raise ValueError(f"{TRACE_DIR_ENV} must not point inside a repository")
    if not _OWNER_ONLY_FILE_PERMISSIONS:
        raise ValueError("full real-data traces require POSIX owner-only file permissions")
    return directory


def _structural(record: dict[str, Any]) -> dict[str, Any]:
    data = record.get("span_data") or {}
    kind = data.get("type", "unknown")
    kept = {key: data[key] for key in _STRUCTURAL_FIELDS.get(kind, ()) if key in data}
    if kind == "custom" and kept.get("name") != "patient2agent.verification":
        kept.pop("data", None)  # only harness-owned aggregate payloads are retained
    error = record.get("error")
    return {
        "id": record.get("id"),
        "parent_id": record.get("parent_id"),
        "started_at": record.get("started_at"),
        "ended_at": record.get("ended_at"),
        "type": kind,
        **kept,
        # Error data can carry tool payloads; keep only the SDK's static message.
        "error": error.get("message") if isinstance(error, dict) else None,
    }


def _full(span) -> dict[str, Any]:
    record = span.export() or {}
    data = span.span_data
    for attribute in ("input", "response"):
        value = getattr(data, attribute, None)
        if value is not None and attribute not in record.get("span_data", {}):
            dumped = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
            record.setdefault("span_data", {})[attribute] = dumped
    return record


class TraceCollector:
    def __init__(self, trace_id: str, level: str):
        self.trace_id, self.level = trace_id, level
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, span) -> None:
        record = _full(span) if self.level == "full" else _structural(span.export() or {})
        with self._lock:
            self.records.append(record)


class LocalTraceRouter(TracingProcessor):
    """Routes finished spans to the collector of the run that owns their trace."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._collectors: dict[str, TraceCollector] = {}

    def register(self, collector: TraceCollector) -> None:
        with self._lock:
            self._collectors[collector.trace_id] = collector

    def unregister(self, trace_id: str) -> None:
        with self._lock:
            self._collectors.pop(trace_id, None)

    def on_trace_start(self, trace) -> None:
        pass

    def on_trace_end(self, trace) -> None:
        pass

    def on_span_start(self, span) -> None:
        pass

    def on_span_end(self, span) -> None:
        with self._lock:
            collector = self._collectors.get(span.trace_id)
        if collector is not None:
            collector.add(span)

    def shutdown(self) -> None:
        with self._lock:
            self._collectors.clear()

    def force_flush(self) -> None:
        pass


ROUTER = LocalTraceRouter()


def install_local_tracing() -> None:
    """Make the local router the only processor; any default/network exporter is removed.

    This is process-wide by design: no OpenAI or third-party exporter can coexist.
    """
    set_trace_processors([ROUTER])
    set_tracing_disabled(False)


def write_trace(
    collector: TraceCollector, directory: Path, *, synthetic: bool, metadata: dict
) -> Path:
    """Write exclusively, using owner-only mode on POSIX.

    Full real-data files require POSIX permissions; other platforms retain support
    for synthetic and structural traces without claiming POSIX mode enforcement.
    """
    if collector.level == "full" and not synthetic and not _OWNER_ONLY_FILE_PERMISSIONS:
        raise ValueError("full real-data traces require POSIX owner-only file permissions")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"{collector.trace_id}.jsonl"
    header = {
        "object": "patient2agent.trace",
        "trace_id": collector.trace_id,
        "level": collector.level,
        "synthetic": synthetic,
        "written_at": time.time(),
        **metadata,
    }
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        for item in (header, *collector.records):
            handle.write(json.dumps(item, default=str, ensure_ascii=True) + "\n")
    return path
