"""HybridEngine: ObservationPack projection + local/cloud compaction routing."""

from __future__ import annotations

import hashlib
import json
import logging
import os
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
REFOLD_STRIDE = 3             # max NEW folds per select_context pass (prefix-cache churn guard)
REFOLD_PENDING_MAX_CHARS = 24_000  # valve: if deferred folds exceed this, fold the whole backlog now
SYMBOL_BUDGET_LINES = 20      # structural lines kept from the omitted middle of a fold
QUERY_GUARD_MIN_TERMS = 2     # distinct latest-user terms that must appear in a block
QUERY_GUARD_MIN_OVERLAP = 0.20  # ...and cover at least this share of the query terms
_QUERY_STOPWORDS = frozenset({
    "the", "and", "for", "with", "please", "this", "that", "from", "into",
    "what", "when", "where", "which", "your", "you", "are", "was", "were",
    "can", "could", "should", "would", "have", "has", "had", "not", "but",
    "all", "any", "use", "using", "used", "get", "got", "set", "now",
})
# Line-number prefixes from read_file ("   12|...") and cat -n ("    12\t...").
_LINE_NUMBER_PREFIX = re.compile(r"^\s*\d+[|\t:]")
# Text Hermes appends to the user turn that is not the user's request.
_INJECTED_CONTEXT = re.compile(r"<memory-context>.*?(?:</memory-context>|\Z)", re.S)
_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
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
    the full text. Deduped, order-preserving, each line truncated to 120 chars.

    Many Hermes tool results are single-line JSON whose embedded text carries
    escaped newlines (``\\n``), and read_file / cat -n prefix every line with
    a line number; both are unwrapped before matching, or nothing would match."""
    if content.count("\\n") > content.count("\n"):
        content = content.replace("\\r\\n", "\n").replace("\\n", "\n")
        content = content.replace("\\t", "\t").replace('\\"', '"')
    seen: set[str] = set()
    out: List[str] = []
    for line in content.split("\n"):
        body = _LINE_NUMBER_PREFIX.sub("", line, count=1)
        stripped = line.strip()
        if not stripped or stripped in seen:
            continue
        if any(p.match(body) for p in _SYMBOL_PATTERNS):
            seen.add(stripped)
            out.append(stripped[:120])
            if len(out) >= limit:
                break
    return out


def _query_terms(text: str) -> List[str]:
    """Content words of the user's request: Latin words (lowercase, length
    >= 3, stopwords out) plus CJK bigrams, since Chinese has no spaces.
    Injected <memory-context> recall is removed first: it is not the user's
    request, and its ~100+ terms would dilute the overlap ratio so far that
    the guard could never fire."""
    text = _INJECTED_CONTEXT.sub(" ", text or "")
    terms = [t for t in re.findall(r"[a-z0-9_][a-z0-9_-]*", text.lower())
             if len(t) >= 3 and t not in _QUERY_STOPWORDS]
    for run in _CJK_RUN.findall(text):
        terms.extend(run[i:i + 2] for i in range(len(run) - 1))
    return list(dict.fromkeys(terms))  # de-duplicate, preserve order


def _overlaps_query(content: str, terms: List[str]) -> bool:
    """Query guard: a block touching the latest user message is not folded.
    Requires at least QUERY_GUARD_MIN_TERMS distinct terms present (Latin as
    whole words, CJK bigrams as substrings), covering QUERY_GUARD_MIN_OVERLAP
    of the query's terms."""
    if len(terms) < QUERY_GUARD_MIN_TERMS:
        return False
    lowered = content.lower()
    hits = 0
    for t in terms:
        if _CJK_RUN.fullmatch(t):
            hits += t in content
        elif t in lowered and re.search(rf"(?<![a-z0-9_]){re.escape(t)}(?![a-z0-9_])", lowered):
            hits += 1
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
            for f in d.iterdir():
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink(missing_ok=True)
            if not any(d.iterdir()):
                d.rmdir()
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.debug("obs-pack: prune failed: %s", exc)


# Fold state survives a new engine instance for the same session (agent-cache
# eviction, gateway restart, hygiene's fresh per-run agent) and is carried
# across compaction rotation. Only bookkeeping is stored, never tool output.
STATE_FILE = "_state.json"
STATE_VERSION = 2  # 2: counts are capped at SEND_COUNT_CAP; files from v1 are ignored
# A send count only matters until the handle's fold threshold, so it stops here:
# counts that grow on every request would rewrite the state file every request.
SEND_COUNT_CAP = FULL_SENDS_BEFORE_PROJECTION + REFOLD_KEEP_RECENT + 1
# In-use archives and the state file are touched when older than this, so the
# 30-day prune never removes an archive a live conversation's folds point at.
REFRESH_AFTER_S = 24 * 3600


def _state_dir(session_id: str) -> Optional[Path]:
    """Session dir for the state file, or None for an empty or unsafe id."""
    if not session_id or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", session_id) or ".." in session_id:
        return None
    return _archive_root() / session_id


def _load_state(session_id: str) -> Optional[Dict[str, Any]]:
    d = _state_dir(session_id)
    if d is None:
        return None
    try:
        p = d / STATE_FILE
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        hexchars = set("0123456789abcdef")
        def ok(h: Any) -> bool:
            return isinstance(h, str) and len(h) == 16 and set(h) <= hexchars
        if not isinstance(data, dict) or data.get("v") != STATE_VERSION:
            return None
        order = [h for h in data.get("order", []) if ok(h)]
        counts = {h: c for h, c in (data.get("counts") or {}).items()
                  if ok(h) and isinstance(c, int) and c > 0}
        folded = [h for h in data.get("folded", []) if ok(h)]
        counts = {h: min(c, SEND_COUNT_CAP) for h, c in counts.items()}
        return {"order": list(dict.fromkeys(order)), "counts": counts, "folded": folded}
    except Exception as exc:
        logger.debug("obs-pack: state load for %s failed: %s", session_id, exc)
        return None


def _save_state(session_id: str, order: List[str], counts: Dict[str, int], folded: set) -> None:
    d = _state_dir(session_id)
    if d is None:
        return
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / (STATE_FILE + ".tmp")
        tmp.write_text(json.dumps({"v": STATE_VERSION, "order": order, "counts": counts,
                                   "folded": sorted(folded)}), encoding="utf-8")
        tmp.replace(d / STATE_FILE)  # atomic: a crash never leaves a half-written state file
    except Exception as exc:
        logger.debug("obs-pack: state save for %s failed: %s", session_id, exc)


def _clear_state(session_id: str) -> None:
    d = _state_dir(session_id)
    if d is None:
        return
    try:
        (d / STATE_FILE).unlink(missing_ok=True)
    except Exception as exc:
        logger.debug("obs-pack: state clear for %s failed: %s", session_id, exc)


def _touch_live_files(session_id: str, handles: List[str]) -> None:
    """Keep the state file and the archives this request still uses younger
    than the prune cutoff. Archives written in an earlier session directory
    (after a rotation) are left alone: they stay reachable through recall's
    cross-session lookup until they age out."""
    d = _state_dir(session_id)
    if d is None:
        return
    cutoff = time.time() - REFRESH_AFTER_S
    try:
        for f in [d / STATE_FILE] + [d / f"{h}.txt" for h in handles]:
            try:
                st = f.stat()
            except OSError:
                continue
            if st.st_mtime < cutoff:
                os.utime(f, None)
    except Exception as exc:
        logger.debug("obs-pack: touch for %s failed: %s", session_id, exc)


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
        # ObservationPack state is set up BEFORE the base constructor, so a
        # lifecycle hook (bind_session_state / on_session_reset) fired from it
        # finds every attribute in place.
        self._obs_send_counts: Dict[str, int] = {}
        self._obs_archived: set[str] = set()
        self._obs_order: List[str] = []  # distinct oversized handles, first-seen order (ReFold horizon)
        self._obs_folded: set[str] = set()  # sticky: once folded, a handle stays folded
        self._obs_raw_canon: Dict[str, Optional[str]] = {}  # raw sha16 -> canonical handle (None: below threshold)
        self._obs_canon_text: Dict[str, str] = {}  # canonical handle -> canonical text
        self._obs_packed: Dict[tuple, str] = {}  # (handle, tool name) -> folded text
        self._obs_dedup_hits = 0
        self._obs_guarded: set[str] = set()
        self._obs_guard_key: tuple = ()
        self._obs_guard_cache: Dict[str, bool] = {}
        self._obs_session_id = ""
        self._obs_rotation_from: Optional[str] = None
        self._obs_reset_pending = False  # on_session_reset ran; a same-id rebind clears the state file
        self._obs_touched: Dict[str, float] = {}  # session id -> last live-file touch time
        super().__init__(config=config, **overrides)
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
    #
    # ObservationPack fold state (send counts, first-seen order, folded set)
    # follows the CONVERSATION, not the engine instance or the session id:
    #   - compaction rotation (on_session_start, boundary_reason="compression")
    #     carries it from the parent session to the child;
    #   - a new engine for an existing session (agent-cache eviction, gateway
    #     restart, hygiene's fresh per-run agent) restores it from disk;
    #   - /new, /reset (on_session_reset) and switching to another session
    #     start clean, and /resume restores the resumed session's own state.
    # Otherwise every rotation or restart re-sent each oversized result in
    # full 2-5 more times before it folded again.

    def _obs_clear(self) -> None:
        self._obs_send_counts.clear()
        self._obs_archived.clear()
        self._obs_order.clear()
        self._obs_folded.clear()
        self._obs_raw_canon.clear()
        self._obs_canon_text.clear()
        self._obs_packed.clear()
        self._obs_dedup_hits = 0
        self._obs_guarded.clear()
        self._obs_guard_key = ()
        self._obs_guard_cache = {}

    def _obs_restore(self, session_id: str) -> bool:
        state = _load_state(session_id)
        if not state:
            return False
        self._obs_order[:] = state["order"]
        known = set(self._obs_order)
        self._obs_send_counts.update({h: c for h, c in state["counts"].items() if h in known})
        self._obs_folded.update(h for h in state["folded"] if h in known)
        return True

    def _obs_persist(self) -> None:
        _save_state(self._obs_session_id, self._obs_order, self._obs_send_counts, self._obs_folded)

    def on_session_start(self, session_id: str, **kwargs) -> None:
        rotating = kwargs.get("boundary_reason") == "compression"
        self._obs_rotation_from = (kwargs.get("old_session_id") or self._obs_session_id) if rotating else None
        try:
            super().on_session_start(session_id, **kwargs)
        finally:
            self._obs_rotation_from = None

    def on_session_reset(self) -> None:
        super().on_session_reset()
        # /new, /reset: clean slate. A following bind to a different id loads
        # that session's state (/resume); a same-id rebind must not bring the
        # old conversation's folds back, so it also deletes the state file.
        self._obs_clear()
        self._obs_reset_pending = True

    def bind_session_state(self, session_db: Any = None, session_id: str = "", *, persistence: Any = None) -> None:
        super().bind_session_state(session_db=session_db, session_id=session_id, persistence=persistence)
        new_id = session_id or ""
        rotation_from = getattr(self, "_obs_rotation_from", None)
        if rotation_from is not None:
            # Compaction rotation: same conversation under a new id. Keep the
            # in-memory state; a fresh engine (no state yet) loads the parent's.
            if not self._obs_order:
                self._obs_restore(rotation_from)
            self._obs_session_id = new_id
            # Rewrite the archives of the handles still in the request into the
            # child session's folder (done lazily on the next pass): the parent
            # folder's copies age out, and these are the ones kept live.
            self._obs_archived.clear()
            self._obs_persist()
        elif new_id != self._obs_session_id:
            self._obs_clear()
            self._obs_session_id = new_id
            self._obs_restore(new_id)
        elif self._obs_reset_pending:
            _clear_state(new_id)
        self._obs_reset_pending = False
        if not HybridEngine._PRUNED_THIS_PROCESS:
            HybridEngine._PRUNED_THIS_PROCESS = True
            _prune_old_archives()

    # ── ObservationPack projection ─────────────────────────────────────

    def _guard_hit(self, handle: str, terms: List[str]) -> bool:
        """Query-guard verdict, cached per handle for the current term set.
        Terms change once per user turn while select_context runs on every
        request of a tool loop, so each block is scanned once per turn."""
        key = tuple(terms)
        if key != self._obs_guard_key:
            self._obs_guard_key = key
            self._obs_guard_cache = {}
        hit = self._obs_guard_cache.get(handle)
        if hit is None:
            hit = _overlaps_query(self._obs_canon_text[handle], terms)
            self._obs_guard_cache[handle] = hit
        return hit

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

        # Pass 1: canonicalize (memoized by raw hash), archive, count one send
        # per distinct handle per pass, and decide eligibility per handle.
        slots: List[Optional[str]] = []          # per message: canonical handle or None
        tool_names: Dict[str, str] = {}
        seen_this_pass: set[str] = set()
        state_changed = False                    # anything the state file records moved this pass
        for msg in request_messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if (not isinstance(msg, dict) or msg.get("role") != "tool"
                    or not isinstance(content, str) or len(content) < PACK_THRESHOLD_CHARS
                    or content.startswith("[ObservationPack:")):
                slots.append(None)  # canonical text is never longer than the raw text
                continue
            raw = _make_handle(content)
            if raw not in self._obs_raw_canon:
                # DeLoop: archive by canonical form, so whitespace-noise
                # duplicates of an earlier result share one handle and file.
                canonical = _canonicalize(content)
                if len(canonical) < PACK_THRESHOLD_CHARS:
                    self._obs_raw_canon[raw] = None
                else:
                    handle = _make_handle(canonical)
                    if handle in self._obs_canon_text:
                        self._obs_dedup_hits += 1  # a new whitespace variant of a known result
                    else:
                        self._obs_canon_text[handle] = canonical
                        self._obs_order.append(handle)
                        state_changed = True
                    self._obs_raw_canon[raw] = handle
            handle = self._obs_raw_canon[raw]
            if handle is None:
                slots.append(None)
                continue
            if handle not in self._obs_archived and _archive(self._obs_session_id, handle,
                                                              self._obs_canon_text[handle]):
                self._obs_archived.add(handle)
            if handle not in seen_this_pass:
                seen_this_pass.add(handle)
                # The count only matters up to the fold threshold; past the cap
                # it is frozen, so a steady-state request changes nothing and
                # the state file is not rewritten.
                if self._obs_send_counts.get(handle, 0) < SEND_COUNT_CAP:
                    self._obs_send_counts[handle] = self._obs_send_counts.get(handle, 0) + 1
                    state_changed = True
            tool_names.setdefault(handle, msg.get("tool_name") or msg.get("name") or "unknown")
            slots.append(handle)

        if self._obs_session_id and seen_this_pass \
                and time.time() - self._obs_touched.get(self._obs_session_id, 0.0) > REFRESH_AFTER_S:
            # At most once a day per session: keep the state file and the
            # archives this request still uses younger than the prune cutoff.
            self._obs_touched[self._obs_session_id] = time.time()
            _touch_live_files(self._obs_session_id, sorted(seen_this_pass))
        # Fold decision per handle. Folds are sticky: re-expanding a folded
        # block would rewrite an earlier part of the request and invalidate
        # the provider prompt cache on every pass. The only exception is the
        # query guard, which re-expands a block the user is asking about now.
        # REFOLD_STRIDE caps NEW folds per pass, oldest first-seen first.
        fold: set[str] = set()
        new_candidates: List[str] = []
        for handle in seen_this_pass:
            if handle not in self._obs_archived:
                continue
            sticky = handle in self._obs_folded
            if not sticky and not _fold_eligible(self._obs_send_counts[handle], self._obs_order, handle):
                continue
            if query_terms and self._guard_hit(handle, query_terms):
                self._obs_guarded.add(handle)
                continue
            if sticky:
                fold.add(handle)
            else:
                new_candidates.append(handle)
        new_candidates.sort(key=self._obs_order.index)
        deferred = new_candidates[REFOLD_STRIDE:]
        if sum(len(self._obs_canon_text[h]) for h in deferred) > REFOLD_PENDING_MAX_CHARS:
            # Valve (sfoltire pending_max_chars): a large backlog, e.g. after a
            # resume or restart, folds in one pass. Trickling it at STRIDE per
            # pass would keep the context bloated and still churn the cache
            # on every one of those passes.
            fold.update(new_candidates)
        else:
            fold.update(new_candidates[:REFOLD_STRIDE])
        newly_folded = fold - self._obs_folded
        self._obs_folded.update(fold)
        state_changed = state_changed or bool(newly_folded)
        if state_changed:
            self._obs_persist()  # only when something it records moved; small JSON, atomic replace

        if not fold:
            return None
        out: List[Dict[str, Any]] = []
        for msg, handle in zip(request_messages, slots):
            if handle is None or handle not in fold:
                out.append(msg)
                continue
            key = (handle, tool_names[handle])
            packed_text = self._obs_packed.get(key)
            if packed_text is None:  # deterministic, so cached: identical bytes every pass
                canonical = self._obs_canon_text[handle]
                packed_text = (_header(handle, tool_names[handle], len(canonical))
                               + "\n" + _excerpt(canonical))
                self._obs_packed[key] = packed_text
            packed = dict(msg)
            packed["content"] = packed_text
            out.append(packed)
        return out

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
            "obs_pack_query_guarded": len(self._obs_guarded),
            "refold_keep_recent": REFOLD_KEEP_RECENT,
        })
        return status
