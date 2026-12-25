"""HybridEngine: ObservationPack projection + local/cloud compaction routing."""

from __future__ import annotations

import hashlib
import json
import logging
import re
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

# ReFold / DeLoop constants (adapted from jonidimo/sfoltire, AGPL-3.0-only;
# mechanisms only, reimplemented in Python for this MIT plugin).
REFOLD_KEEP_RECENT = 3        # distinct oversized blocks kept full by recency horizon
REFOLD_STRIDE = 3             # max folds per select_context pass (prefix-cache churn guard)
SYMBOL_BUDGET_LINES = 20      # structural lines kept from the omitted middle of a fold
QUERY_GUARD_MIN_TERMS = 2     # distinct latest-user terms that must appear in a block
QUERY_GUARD_MIN_OVERLAP = 0.20  # ...and cover at least this share of the query terms
_QUERY_STOPWORDS = frozenset({
    "the", "and", "for", "with", "please", "this", "that", "from", "into",
    "what", "when", "where", "which", "your", "you", "are", "was", "were",
    "can", "could", "should", "would", "have", "has", "had", "not", "but",
    "all", "any", "use", "using", "used", "get", "got", "set", "now",
})
_SYMBOL_PATTERNS = (
    re.compile(r"^\s*(def |class |async def |fn |pub |export |function )"),
    re.compile(r"^\s*(import |from \S+ import |#include |use \S+;)"),
    re.compile(r"^\s*\"[^\"]+\"\s*:"),                       # JSON keys
    re.compile(r"^\s*[-*]\s+\[[\sx]\]"),                     # task-list lines
    re.compile(r"^\s*(const |let |var )\w+\s*="),
    re.compile(r"^\s*@\w+"),                                 # decorators / annotations
    re.compile(r"^\s*#{1,4}\s+\S"),                          # markdown headings
)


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


def _canonicalize(content: str) -> str:
    """DeLoop canonical form: CRLF/CR -> LF, trailing whitespace stripped per
    line, runs of 3+ blank lines collapsed to one blank line, outer whitespace
    stripped. Two tool results differing only in such noise share one handle
    and one archive file, so repeated identical output folds once."""
    text = content.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _symbol_lines(content: str, limit: int = SYMBOL_BUDGET_LINES) -> List[str]:
    """Structural lines (defs, imports, JSON keys, headings, ...) from the
    omitted middle of a fold, so the model keeps structural knowledge without
    the full text. Deduped, order-preserving, each line truncated to 120 chars."""
    seen: set[str] = set()
    out: List[str] = []
    for line in content.split("\n"):
        stripped = line.strip()
        if not stripped or stripped in seen:
            continue
        if any(p.match(line) for p in _SYMBOL_PATTERNS):
            seen.add(stripped)
            out.append(stripped[:120])
            if len(out) >= limit:
                break
    return out


def _query_terms(text: str) -> List[str]:
    """Content words of a user message: lowercase, length >= 3, stopwords out."""
    terms = [t for t in re.findall(r"[a-z0-9_][a-z0-9_-]*", text.lower())
             if len(t) >= 3 and t not in _QUERY_STOPWORDS]
    # de-duplicate, preserve order
    return list(dict.fromkeys(terms))


def _overlaps_query(content: str, terms: List[str]) -> bool:
    """Query guard: a block touching the latest user message is not folded.
    Requires at least QUERY_GUARD_MIN_TERMS distinct terms present as words,
    covering QUERY_GUARD_MIN_OVERLAP of the query's content words."""
    if len(terms) < QUERY_GUARD_MIN_TERMS:
        return False
    lowered = content.lower()
    hits = sum(1 for t in terms if re.search(rf"\b{re.escape(t)}\b", lowered))
    return hits >= QUERY_GUARD_MIN_TERMS and hits / len(terms) >= QUERY_GUARD_MIN_OVERLAP


def _fold_eligible(count: int, order: List[str], handle: str,
                   keep_recent: int = REFOLD_KEEP_RECENT) -> bool:
    """ReFold recency horizon. Blocks outside the keep_recent most recently
    first-seen fold after FULL_SENDS_BEFORE_PROJECTION full sends. Blocks
    inside the keep_recent horizon get keep_recent extra full sends (so the
    newest blocks are not folded before the model has used them), then fold
    too. Without the extra-send rule the newest blocks would stay full
    forever whenever exactly keep_recent + 1 distinct blocks exist."""
    if count <= FULL_SENDS_BEFORE_PROJECTION:
        return False
    if handle in order[-keep_recent:]:
        return count > FULL_SENDS_BEFORE_PROJECTION + keep_recent
    return True


def _message_text(message: Any) -> str:
    """Text of a message whose content may be a plain string, a content-block
    list (multimodal), or a dict carrying a content field."""
    if isinstance(message, str):
        return message
    if isinstance(message, dict):
        return _message_text(message.get("content", ""))
    if isinstance(message, list):
        parts = []
        for block in message:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return ""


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
    middle = content[HEAD_CHARS:len(content) - TAIL_CHARS] if TAIL_CHARS else content[HEAD_CHARS:]
    omitted = len(content) - HEAD_CHARS - TAIL_CHARS
    symbols = _symbol_lines(middle)
    symbol_block = ""
    if symbols:
        symbol_block = ("\n\n[symbol lines from omitted middle — "
                        "structural only, full text via obs_recall]\n"
                        + "\n".join("│ " + s for s in symbols))
    return (content[:HEAD_CHARS]
            + f"\n\n[... {omitted} chars omitted — use obs_recall to retrieve exact pages ...]"
            + symbol_block
            + "\n\n"
            + content[-TAIL_CHARS:])


def _header(handle: str, tool_name: str, original_len: int) -> str:
    return (f"[ObservationPack: handle={handle} tool={tool_name} original_len={original_len} "
            f"refold_keep_recent={REFOLD_KEEP_RECENT}]\n"
            f"This {tool_name} result was folded (ReFold/DeLoop) after repeated full sends: "
            f"first {HEAD_CHARS} and last {TAIL_CHARS} characters shown, structural symbol "
            f"lines from the omitted middle included where present. If you need anything "
            f"from the omitted middle, call obs_recall(handle=\"{handle}\", offset=N) instead "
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
        self._obs_order: List[str] = []  # distinct oversized handles, first-seen order (ReFold horizon)
        self._obs_folded: set[str] = set()
        self._obs_fold_offset = 0  # stride rotation start over the fold candidates
        self._obs_dedup_hits = 0
        self._obs_query_guarded = 0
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
        self._obs_order.clear()
        self._obs_folded.clear()
        self._obs_fold_offset = 0
        self._obs_dedup_hits = 0
        self._obs_query_guarded = 0
        if not HybridEngine._PRUNED_THIS_PROCESS:
            HybridEngine._PRUNED_THIS_PROCESS = True
            _prune_old_archives()

    # ── ObservationPack projection ─────────────────────────────────────

    def select_context(self, request_messages, *, conversation_messages=None,
                       incoming_message=None, budget_tokens=0):
        if not request_messages:
            return None
        # Query guard: latest user text (incoming message wins, else last user
        # message in the request). Blocks overlapping it are never folded, so
        # the model never loses the result it is currently being asked about.
        latest_user = _message_text(incoming_message)
        if not latest_user.strip():
            for msg in reversed(request_messages or []):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    latest_user = _message_text(msg.get("content", ""))
                    if latest_user.strip():
                        break
        query_terms = _query_terms(latest_user)

        # Pass 1: canonicalize, archive, count sends, decide eligibility.
        # Decisions are recorded per index; folding itself happens in pass 2
        # so the stride cap can rotate across passes instead of always
        # deferring the same trailing candidates.
        decisions: List[Optional[Dict[str, Any]]] = []
        for msg in request_messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if (not isinstance(msg, dict) or msg.get("role") != "tool"
                    or not isinstance(content, str) or content.startswith("[ObservationPack:")):
                decisions.append(None)
                continue
            # DeLoop: archive by canonical form, so whitespace-noise duplicates
            # of an earlier result share one handle and one archive file.
            canonical = _canonicalize(content)
            if len(canonical) < PACK_THRESHOLD_CHARS:
                decisions.append(None)
                continue
            handle = _make_handle(canonical)
            if handle not in self._obs_order:
                self._obs_order.append(handle)
            elif handle in self._obs_archived and _make_handle(content) != handle:
                self._obs_dedup_hits += 1
            if handle not in self._obs_archived and _archive(self._obs_session_id, handle, canonical):
                self._obs_archived.add(handle)
            count = self._obs_send_counts.get(handle, 0) + 1
            self._obs_send_counts[handle] = count
            eligible = handle in self._obs_archived and _fold_eligible(count, self._obs_order, handle)
            guarded = bool(query_terms) and eligible and _overlaps_query(canonical, query_terms)
            if guarded:
                self._obs_query_guarded += 1
            decisions.append({
                "canonical": canonical, "handle": handle,
                "tool_name": msg.get("tool_name") or msg.get("name") or "unknown",
                "foldable": eligible and not guarded,
            })

        candidates = [i for i, d in enumerate(decisions) if d and d["foldable"]]
        fold_at: set[int] = set()
        if len(candidates) <= REFOLD_STRIDE:
            fold_at = set(candidates)
        elif candidates:
            start = self._obs_fold_offset % len(candidates)
            fold_at = {candidates[(start + k) % len(candidates)] for k in range(REFOLD_STRIDE)}
            self._obs_fold_offset = (start + REFOLD_STRIDE) % len(candidates)

        changed = bool(fold_at)
        out: List[Dict[str, Any]] = []
        for i, msg in enumerate(request_messages):
            d = decisions[i]
            if i not in fold_at or d is None:
                out.append(msg)
                continue
            packed = dict(msg)
            packed["content"] = (_header(d["handle"], d["tool_name"], len(d["canonical"]))
                                 + "\n" + _excerpt(d["canonical"]))
            self._obs_folded.add(d["handle"])
            out.append(packed)
        return out if changed else None

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [_OBS_RECALL_SCHEMA]

    def handle_tool_call(self, name: str, args: Dict[str, Any], **kwargs: Any) -> str:
        if name != "obs_recall":
            return json.dumps({"error": f"Unknown tool: {name}"})
        if not isinstance(args, dict):
            args = {}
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
            "obs_pack_projected": len(self._obs_folded),
            "obs_pack_distinct": len(self._obs_order),
            "obs_pack_dedup_hits": self._obs_dedup_hits,
            "obs_pack_query_guarded": self._obs_query_guarded,
            "refold_keep_recent": REFOLD_KEEP_RECENT,
        })
        return status
