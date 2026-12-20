"""HybridEngine: ObservationPack projection + local/cloud compaction routing."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.context_compressor import ContextCompressor
from agent.model_metadata import is_local_endpoint

from .vcc.engine import VccEngine

logger = logging.getLogger(__name__)

ENGINE_NAME = "hybrid"

# ObservationPack constants (SoL-Pi V2).
PACK_THRESHOLD_CHARS = 4096
HEAD_CHARS = 2048
TAIL_CHARS = 1536
FULL_SENDS_BEFORE_PROJECTION = 2
ARCHIVE_MAX_AGE_DAYS = 30


# ─── Archive helpers ──────────────────────────────────────────────────

def _archive_root() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "obs-pack"


def _archive_path(session_id: str, handle: str) -> Path:
    d = _archive_root() / (session_id or "_default")
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{handle}.txt"


def _make_handle(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16]


def _archive(session_id: str, handle: str, content: str) -> bool:
    try:
        p = _archive_path(session_id, handle)
        if not p.exists():
            p.write_text(content, encoding="utf-8", errors="replace")
        return True
    except Exception as exc:
        logger.debug("obs-pack: archive %s failed: %s", handle, exc)
        return False


def _load(session_id: str, handle: str) -> Optional[str]:
    """Read a handle, falling back to any session dir (compaction can rotate the session id)."""
    if not handle or not all(c in "0123456789abcdef" for c in handle):
        return None
    try:
        p = _archive_path(session_id, handle)
        if p.exists():
            return p.read_text(encoding="utf-8", errors="replace")
        for alt in _archive_root().glob(f"*/{handle}.txt"):
            return alt.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        logger.debug("obs-pack: load %s failed: %s", handle, exc)
    return None


def _prune_old_archives() -> None:
    cutoff = time.time() - ARCHIVE_MAX_AGE_DAYS * 86400
    try:
        for d in _archive_root().iterdir():
            if not d.is_dir():
                continue
            for f in d.glob("*.txt"):
                if f.stat().st_mtime < cutoff:
                    f.unlink(missing_ok=True)
            if not any(d.iterdir()):
                d.rmdir()
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.debug("obs-pack: prune failed: %s", exc)


def _excerpt(content: str) -> str:
    if len(content) <= HEAD_CHARS + TAIL_CHARS:
        return content
    omitted = len(content) - HEAD_CHARS - TAIL_CHARS
    return (content[:HEAD_CHARS]
            + f"\n\n[... {omitted} chars omitted — use obs_recall to retrieve exact pages ...]\n\n"
            + content[-TAIL_CHARS:])


def _header(handle: str, tool_name: str, original_len: int) -> str:
    return (f"[ObservationPack: handle={handle} tool={tool_name} original_len={original_len}]\n"
            f"This {tool_name} result was shortened to its first {HEAD_CHARS} and last {TAIL_CHARS} "
            f"characters after being sent in full {FULL_SENDS_BEFORE_PROJECTION} times. If you need "
            f"anything from the omitted middle, call obs_recall(handle=\"{handle}\", offset=N) instead "
            f"of re-running the {tool_name} call or guessing.")


_OBS_RECALL_SCHEMA = {
    "name": "obs_recall",
    "description": (
        "Read back the exact full text of a tool result that was shortened to save context. "
        "Shortened results begin with '[ObservationPack: handle=<16 hex chars> ...]' and show only "
        "a head and tail excerpt. Use this when you need content from the omitted middle (exact "
        "lines, values, paths, errors) instead of re-running the original tool call, which may "
        "be slow, have side effects, or return different output now. Page through long results "
        "with offset (has_more in the reply says whether more remains). Do not use it for results "
        "that were never shortened, or for older conversation turns removed by compaction; use "
        "session_search for those."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "handle": {"type": "string", "description": "The ObservationPack handle (16 hex chars)."},
            "offset": {"type": "integer", "description": "Character offset to start from (default 0).",
                       "default": 0},
            "limit": {"type": "integer", "description": "Maximum characters to return (default 8192).",
                      "default": 8192},
        },
        "required": ["handle"],
    },
}


# ─── Engine ───────────────────────────────────────────────────────────

class HybridEngine(VccEngine):
    """vcc engine whose projection is used only on local endpoints, plus ObservationPack."""

    _PRUNED_THIS_PROCESS = False

    def __init__(self, *, config=None, **overrides: Any) -> None:
        self._hyb_aux_ceiling: Optional[int] = None
        super().__init__(config=config, **overrides)
        self._obs_send_counts: Dict[str, int] = {}
        self._obs_archived: set[str] = set()
        self._obs_session_id = ""
        self._hyb_local_runs = 0
        self._hyb_cloud_runs = 0

    @property
    def name(self) -> str:
        return ENGINE_NAME

    # ── Routing ────────────────────────────────────────────────────────

    def _hyb_is_local(self) -> bool:
        try:
            return bool(self.base_url) and is_local_endpoint(self.base_url)
        except Exception:
            return False

    # vcc pins this to None because its summary never calls a model. That is only true on the
    # local path; on the cloud path the stock summariser's window must still cap the trigger.
    @property
    def _aux_context_ceiling(self) -> Optional[int]:
        return None if self._hyb_is_local() else self._hyb_aux_ceiling

    @_aux_context_ceiling.setter
    def _aux_context_ceiling(self, value: Optional[int]) -> None:
        self._hyb_aux_ceiling = value

    def _generate_summary(self, turns_to_summarize, focus_topic=None, memory_context="",
                          bypass_cooldown=False):
        if self._hyb_is_local():
            self._hyb_local_runs += 1
            logger.info("hybrid: local endpoint %s -> vcc projection", self.base_url)
            return super()._generate_summary(turns_to_summarize, focus_topic, memory_context,
                                             bypass_cooldown)
        self._hyb_cloud_runs += 1
        logger.info("hybrid: non-local endpoint %s -> stock LLM summary", self.base_url or "(none)")
        return ContextCompressor._generate_summary(self, turns_to_summarize, focus_topic,
                                                   memory_context, bypass_cooldown)

    # ── Session ────────────────────────────────────────────────────────

    def bind_session_state(self, session_db: Any = None, session_id: str = "", *, persistence: Any = None) -> None:
        super().bind_session_state(session_db=session_db, session_id=session_id, persistence=persistence)
        self._obs_session_id = session_id or ""
        self._obs_send_counts.clear()
        self._obs_archived.clear()
        if not HybridEngine._PRUNED_THIS_PROCESS:
            HybridEngine._PRUNED_THIS_PROCESS = True
            _prune_old_archives()

    # ── ObservationPack projection ─────────────────────────────────────

    def select_context(self, request_messages, *, conversation_messages=None,
                       incoming_message=None, budget_tokens=0):
        if not request_messages:
            return None
        changed = False
        out: List[Dict[str, Any]] = []
        for msg in request_messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if (not isinstance(msg, dict) or msg.get("role") != "tool"
                    or not isinstance(content, str) or len(content) < PACK_THRESHOLD_CHARS
                    or content.startswith("[ObservationPack:")):
                out.append(msg)
                continue
            handle = _make_handle(content)
            if handle not in self._obs_archived and _archive(self._obs_session_id, handle, content):
                self._obs_archived.add(handle)
            count = self._obs_send_counts.get(handle, 0) + 1
            self._obs_send_counts[handle] = count
            if count <= FULL_SENDS_BEFORE_PROJECTION or handle not in self._obs_archived:
                out.append(msg)
                continue
            tool_name = msg.get("tool_name") or msg.get("name") or "unknown"
            packed = dict(msg)
            packed["content"] = _header(handle, tool_name, len(content)) + "\n" + _excerpt(content)
            out.append(packed)
            changed = True
        return out if changed else None

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [_OBS_RECALL_SCHEMA]

    def handle_tool_call(self, name: str, args: Dict[str, Any], **kwargs: Any) -> str:
        if name != "obs_recall":
            return json.dumps({"error": f"Unknown tool: {name}"})
        handle = str(args.get("handle", "")).strip().lower()
        if not handle:
            return json.dumps({"error": "Missing 'handle' parameter"})
        try:
            offset = max(0, int(args.get("offset", 0) or 0))
            limit = max(1, min(int(args.get("limit", 8192) or 8192), 65536))
        except (TypeError, ValueError):
            return json.dumps({"error": "offset and limit must be integers"})
        text = _load(self._obs_session_id, handle)
        if text is None:
            return json.dumps({"error": f"Handle {handle} not found in the archive."})
        chunk = text[offset:offset + limit]
        return json.dumps({"handle": handle, "offset": offset, "length": len(chunk),
                           "total_length": len(text), "has_more": offset + limit < len(text),
                           "content": chunk}, ensure_ascii=False)

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status.update({
            "hybrid_route": "vcc (local)" if self._hyb_is_local() else "stock LLM (non-local)",
            "hybrid_local_runs": self._hyb_local_runs,
            "hybrid_cloud_runs": self._hyb_cloud_runs,
            "obs_pack_archived": len(self._obs_archived),
            "obs_pack_projected": sum(1 for c in self._obs_send_counts.values()
                                      if c > FULL_SENDS_BEFORE_PROJECTION),
        })
        return status
