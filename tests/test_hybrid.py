"""Tests for hybrid-context. Runs against a real Hermes checkout; no network, LLM calls stubbed."""
import importlib.util
import json
import os
import sys
import tempfile
import time
import types
import uuid
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="hyb-home-")
os.environ["HERMES_HOME"] = HOME
Path(HOME, "config.yaml").write_text("compression:\n  threshold: 0.7\n")

PLUGIN = Path(os.environ.get("HYB_PLUGIN", Path(__file__).resolve().parent.parent))
sys.modules.setdefault("hermes_plugins", types.ModuleType("hermes_plugins")).__path__ = []
spec = importlib.util.spec_from_file_location("hermes_plugins.hybrid_context", PLUGIN / "__init__.py",
                                              submodule_search_locations=[str(PLUGIN)])
pkg = importlib.util.module_from_spec(spec)
sys.modules["hermes_plugins.hybrid_context"] = pkg
spec.loader.exec_module(pkg)
from hermes_plugins.hybrid_context import engine as hyb  # noqa: E402
from agent.context_compressor import ContextCompressor  # noqa: E402
from agent.context_engine import ContextEngine  # noqa: E402

LOCAL = "http://192.168.1.50:8004/v1"
CLOUD = "https://ollama.com/v1"


def make(base_url, session_id=None):
    e = hyb.HybridEngine()
    e.update_model(model="m", context_length=131072, base_url=base_url, api_key="x", provider="custom")
    # Unique per engine: fold state persists on disk under the session id.
    e.bind_session_state(session_db=None, session_id=session_id or f"s-{uuid.uuid4().hex[:12]}")
    return e


def transcript():
    return [
        {"role": "user", "content": "The build in ~/proj is red, please fix it."},
        {"role": "assistant", "content": "Running tests.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "terminal",
                                                          "arguments": json.dumps({"command": "pytest -q"})}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "terminal",
         "content": json.dumps({"output": "E ImportError: cannot import name 'parse'", "exit_code": 1})},
        {"role": "assistant", "content": "Fixed the import; tests pass now."},
    ]


def test_registration_and_type():
    captured = []
    pkg.register(types.SimpleNamespace(register_context_engine=captured.append))
    assert len(captured) == 1 and captured[0].name == "hybrid"
    assert isinstance(captured[0], ContextEngine)
    assert isinstance(captured[0].clone_for_agent(), hyb.HybridEngine)


def test_local_route_uses_vcc_no_llm(monkeypatch):
    e = make(LOCAL)
    assert e._hyb_is_local() and not e._vcc_passthrough
    monkeypatch.setattr(ContextCompressor, "_generate_summary",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM summary called")))
    s = e._generate_summary(transcript())
    assert s and "pytest -q" in s and e._vcc_runs == 1 and e._hyb_local_runs == 1


def test_cloud_route_uses_stock(monkeypatch):
    e = make(CLOUD)
    assert not e._hyb_is_local()
    calls = []
    monkeypatch.setattr(ContextCompressor, "_generate_summary",
                        lambda self, *a, **k: calls.append(1) or "STOCK")
    assert e._generate_summary(transcript()) == "STOCK"
    assert calls == [1] and e._vcc_runs == 0 and e._hyb_cloud_runs == 1


def test_route_follows_model_switch(monkeypatch):
    e = make(CLOUD)
    monkeypatch.setattr(ContextCompressor, "_generate_summary", lambda self, *a, **k: "STOCK")
    assert e._generate_summary(transcript()) == "STOCK"
    e.update_model(model="qwen", context_length=131072, base_url=LOCAL, api_key="x", provider="custom")
    s = e._generate_summary(transcript())
    assert s != "STOCK" and e._vcc_runs == 1


def test_aux_ceiling_only_ignored_locally():
    e = make(CLOUD)
    e._aux_context_ceiling = 32000
    assert e._aux_context_ceiling == 32000
    e.update_model(model="q", context_length=131072, base_url=LOCAL, api_key="x", provider="custom")
    e._aux_context_ceiling = 32000
    assert e._aux_context_ceiling is None


def _req(big):
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"},
            {"role": "tool", "tool_call_id": "t1", "name": "terminal", "content": big},
            {"role": "tool", "tool_call_id": "t2", "name": "terminal", "content": "small"}]


def test_obs_pack_projection_and_recall():
    e = make(LOCAL)
    big = "HEAD-MARK" + "x" * 9000 + "TAIL-MARK"
    req = _req(big)
    # Single distinct oversized block: ReFold horizon gives it
    # FULL_SENDS_BEFORE_PROJECTION + REFOLD_KEEP_RECENT full sends first.
    for _ in range(hyb.FULL_SENDS_BEFORE_PROJECTION + hyb.REFOLD_KEEP_RECENT):
        assert e.select_context(req) is None          # sends 1..5: full
    out = e.select_context(req)                   # send 6: packed
    assert out is not None and req[2]["content"] == big     # input never mutated
    packed = out[2]["content"]
    assert packed.startswith("[ObservationPack:") and "HEAD-MARK" in packed and "TAIL-MARK" in packed
    assert len(packed) < 4200 and out[3]["content"] == "small" and out[2]["tool_call_id"] == "t1"
    handle = packed.split("handle=")[1].split()[0]
    r = json.loads(e.handle_tool_call("obs_recall", {"handle": handle}))
    assert r["total_length"] == len(big) and r["has_more"] and r["content"] == big[:8192]
    r2 = json.loads(e.handle_tool_call("obs_recall", {"handle": handle, "offset": 8192, "limit": 65536}))
    assert r2["content"] == big[8192:] and not r2["has_more"]
    assert "error" in json.loads(e.handle_tool_call("obs_recall", {"handle": "../../etc/passwd"}))
    assert "error" in json.loads(e.handle_tool_call("obs_recall", {"handle": handle, "offset": "x"}))
    assert e.get_tool_schemas()[0]["name"] == "obs_recall"


def test_recall_survives_session_rotation():
    e = make(LOCAL)
    big = "y" * 5000
    req = _req(big)
    for _ in range(6):  # ReFold horizon: 2 + keep_recent full sends, then fold
        out = e.select_context(req)
    handle = out[2]["content"].split("handle=")[1].split()[0]
    e.bind_session_state(session_db=None, session_id="s-rotated")
    assert json.loads(e.handle_tool_call("obs_recall", {"handle": handle}))["total_length"] == 5000


def test_status():
    st = make(LOCAL).get_status()
    assert st["hybrid_route"] == "vcc (local)" and "obs_pack_archived" in st and "vcc_runs" in st
    assert st["refold_keep_recent"] == 3 and st["obs_pack_distinct"] == 0


def _multi_req(bigs, user="go"):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": user}]
    for i, big in enumerate(bigs):
        msgs.append({"role": "tool", "tool_call_id": f"t{i}", "name": "terminal", "content": big})
    return msgs


def test_fold_eligible_horizon_unit():
    order = ["a", "b", "c", "d"]
    assert hyb._fold_eligible(3, order, "a")        # oldest, beyond keep-recent 3
    assert not hyb._fold_eligible(3, order, "d")    # most recent stays full
    assert not hyb._fold_eligible(5, order, "d")    # recent horizon: needs > 2+3
    assert hyb._fold_eligible(6, order, "d")        # ...then folds too
    assert not hyb._fold_eligible(2, order, "a")    # not yet seen full twice
    assert not hyb._fold_eligible(5, ["a"], "a")    # single distinct: needs > 2+3
    assert hyb._fold_eligible(6, ["a"], "a")


def test_refold_keep_recent_horizon():
    e = make(LOCAL)
    bigs = [f"MARK-{i}-" + chr(ord("a") + i) * 5000 for i in range(4)]
    req = _multi_req(bigs)
    assert e.select_context(req) is None
    assert e.select_context(req) is None
    out = e.select_context(req)
    assert out is not None
    assert out[2]["content"].startswith("[ObservationPack:")   # oldest folds first
    assert out[3]["content"] == bigs[1] and out[5]["content"] == bigs[3]  # recent 3 stay full
    assert e.get_status()["obs_pack_distinct"] == 4


def test_refold_stride_defers_folds():
    e = make(LOCAL)
    bigs = [f"S{i}-" + chr(ord("a") + i) * 5000 for i in range(7)]
    req = _multi_req(bigs)
    e.select_context(req)
    e.select_context(req)
    out = e.select_context(req)
    packed = [m for m in out if m["content"].startswith("[ObservationPack:")]
    assert len(packed) == hyb.REFOLD_STRIDE  # 4 eligible, only stride 3 fold per pass
    assert out[5]["content"] == bigs[3]      # first deferred fold stays full this pass


def test_deloop_canonical_dedup():
    assert hyb._canonicalize("a\r\nb  \r\n\r\n\r\nc") == hyb._canonicalize("a\nb\n\nc")
    e = make(LOCAL)
    base = "HEAD-MARK\n" + "q" * 5000 + "\nTAIL-MARK"
    noisy = base.replace("\n", "\r\n") + "\r\n\r\n\r\n"
    req = _req(base)
    e.select_context(req)
    e.select_context(_req(noisy))
    assert len(e._obs_order) == 1 and e._obs_archived == {hyb._make_handle(hyb._canonicalize(base))}
    assert e.get_status()["obs_pack_dedup_hits"] >= 1
    # recall returns the canonical text, not the whitespace-noise variant
    r = json.loads(e.handle_tool_call("obs_recall", {"handle": e._obs_order[0]}))
    assert r["total_length"] == len(hyb._canonicalize(base))


def test_query_guard_blocks_fold():
    e = make(LOCAL)
    big = "zebraquill parser tokenizer module " * 200  # > 4096, hits query terms
    req = _multi_req([big], user="inspect the zebraquill parser module and its tokenizer")
    for _ in range(6):
        assert e.select_context(req) is None
    assert e.get_status()["obs_pack_query_guarded"] >= 1
    out = e.select_context(_multi_req([big], user="go"))
    assert out is not None and out[2]["content"].startswith("[ObservationPack:")


def test_symbol_lines_survive_in_fold():
    e = make(LOCAL)
    big = ("x" * 2048 + "\ndef secret_function():\nclass SecretThing:\n"
           + "y" * 3000 + "TAIL-MARK")
    req = _req(big)
    for _ in range(5):
        assert e.select_context(req) is None
    out = e.select_context(req)
    assert out is not None
    assert "[symbol lines from omitted middle" in out[2]["content"]
    assert "def secret_function():" in out[2]["content"] and "class SecretThing:" in out[2]["content"]


def _pattern(e, req):
    out = e.select_context(req) or req
    return "".join("F" if m["content"].startswith("[ObservationPack:") else "." for m in out[2:])


def test_recent_handles_eventually_fold():
    e = make(LOCAL)
    bigs = [f"R{i}-" + chr(ord("a") + i) * 5000 for i in range(4)]
    req = _multi_req(bigs)
    # oldest folds at pass 3; the 3 recent stay full until pass 6, then fold too
    assert [_pattern(e, req) for _ in range(7)] == \
        ["....", "....", "F...", "F...", "F...", "FFFF", "FFFF"]
    assert e.get_status()["obs_pack_projected"] == 4


def test_folds_are_sticky_never_oscillate():
    # Regression: a rotating stride re-expanded folded blocks on later passes,
    # rewriting earlier request bytes and invalidating the prompt cache.
    e = make(LOCAL)
    bigs = [f"S{i}-" + chr(ord("a") + i) * 5000 for i in range(7)]
    req = _multi_req(bigs)
    seq = [_pattern(e, req) for _ in range(9)]
    assert seq == [".......", ".......", "FFF....", "FFFF...", "FFFF...",
                   "FFFFFFF", "FFFFFFF", "FFFFFFF", "FFFFFFF"]
    for prev, cur in zip(seq, seq[1:]):  # a fold never turns back into full text
        assert all(not (p == "F" and c == ".") for p, c in zip(prev, cur))


def test_query_guard_reexpands_then_refolds():
    e = make(LOCAL)
    big = "zebraquill parser tokenizer module " * 200
    plain = _multi_req([big], user="go")
    assert [_pattern(e, plain) for _ in range(6)][-1] == "F"
    ask = _multi_req([big], user="inspect the zebraquill parser module and its tokenizer")
    assert _pattern(e, ask) == "."      # user asks about it: full text again
    assert _pattern(e, plain) == "F"    # topic moves on: sticky fold resumes


def test_send_counted_once_per_pass_for_duplicates():
    e = make(LOCAL)
    big = "D" * 5000
    req = _multi_req([big, big])  # same result twice in one request
    e.select_context(req)
    assert e._obs_send_counts[e._obs_order[0]] == 1


def test_canonical_below_threshold_not_archived():
    e = make(LOCAL)
    big = "x" * 4000 + "\n\n\n" * 300  # raw 4900, canonical 4000
    assert e.select_context(_req(big)) is None
    assert e._obs_order == [] and e._obs_archived == set()


def test_dedup_hits_only_for_whitespace_variants():
    e = make(LOCAL)
    big = "HEAD-MARK" + "q" * 5000
    e.select_context(_req(big))
    e.select_context(_req(big))  # exact repeat is not a canonical dedup
    assert e.get_status()["obs_pack_dedup_hits"] == 0


def test_query_guard_block_content_and_incoming_dict():
    big = "zebraquill parser tokenizer module " * 200
    block_user = [{"role": "system", "content": "sys"},
                  {"role": "user", "content": [{"type": "text", "text": "inspect the zebraquill parser module and its tokenizer"}]},
                  {"role": "tool", "tool_call_id": "t1", "name": "terminal", "content": big}]
    e = make(LOCAL)
    for _ in range(6):
        assert e.select_context(block_user) is None
    e2 = make(LOCAL)
    for _ in range(6):
        assert e2.select_context(_multi_req([big]), incoming_message={"content": "inspect the zebraquill parser module and its tokenizer"}) is None


def test_obs_recall_non_dict_args():
    e = make(LOCAL)
    assert "error" in json.loads(e.handle_tool_call("obs_recall", None))


def test_symbol_lines_in_escaped_json_and_numbered_lines():
    # Real Hermes tool results: single-line JSON with escaped newlines, and
    # read_file / cat -n line-number prefixes. Both matched nothing before.
    body = "\n".join(f"{i:>6}|def fn_{i}():" if i % 50 == 0 else f"{i:>6}|    x = {i}"
                     for i in range(1, 400))
    assert len(hyb._symbol_lines(body)) == 7
    wrapped = json.dumps({"content": body})
    assert "\n" not in wrapped
    syms = hyb._symbol_lines(wrapped)
    assert len(syms) == 7 and syms[0].endswith("def fn_50():")
    catn = "\n".join(f"{i:>6}\tclass C{i}:" if i % 100 == 0 else f"{i:>6}\tpass" for i in range(1, 300))
    assert len(hyb._symbol_lines(catn)) == 2


def test_query_terms_strip_memory_context():
    user = ("review zebraquill parser\n\n<memory-context>\n[System note: recalled]\n"
            + " ".join(f"recallterm{i}" for i in range(150)) + "\n</memory-context>")
    terms = hyb._query_terms(user)
    assert terms == ["review", "zebraquill", "parser"]
    big = "zebraquill parser output " * 300
    assert hyb._overlaps_query(big, terms)  # would be 2/153 < 20% with the recall left in


def test_query_terms_cjk_bigrams():
    terms = hyb._query_terms("检查仓库代码")
    assert terms == ["检查", "查仓", "仓库", "库代", "代码"]
    assert hyb._overlaps_query("这个仓库的代码有问题 " * 500, terms)
    assert not hyb._overlaps_query("nothing relevant here " * 500, terms)


def test_pending_valve_folds_large_backlog_at_once():
    # Resume/restart: many old results become eligible together. Without the
    # valve they would trickle out at REFOLD_STRIDE per pass.
    e = make(LOCAL)
    bigs = [f"V{i:02d}-" + chr(ord("a") + i) * 5000 for i in range(12)]
    req = _multi_req(bigs)
    seq = [_pattern(e, req) for _ in range(3)]
    assert seq[2] == "F" * 9 + "..."  # 9 eligible, 6 deferred x 5 KB > 24 KB: all 9 fold


def test_packed_bytes_identical_across_passes():
    e = make(LOCAL)
    big = "P" * 9000
    req = _req(big)
    outs = [e.select_context(req) for _ in range(8)]
    assert outs[6][2]["content"] == outs[7][2]["content"] and outs[6][2]["content"].startswith("[ObservationPack:")


# ── fold state across session boundaries ──────────────────────────────

def _folded_engine():
    sid = f"s-{uuid.uuid4().hex[:12]}"
    e = make(LOCAL, sid)
    req = _req("B" * 9000)
    assert [_pattern(e, req) for _ in range(6)][-1] == "F."
    return e, sid, req


def test_compaction_rotation_keeps_folds():
    e, sid, req = _folded_engine()
    child = sid + "-child"
    e.on_session_start(child, boundary_reason="compression", old_session_id=sid)
    assert e._obs_session_id == child
    assert _pattern(e, req) == "F."  # was 2-5 full re-sends before the fix
    assert (Path(HOME) / "obs-pack" / child / hyb.STATE_FILE).exists()


def test_new_engine_same_session_restores():
    # agent-cache eviction, gateway restart, hygiene's fresh per-run agent
    _, sid, req = _folded_engine()
    e2 = make(LOCAL, sid)
    assert _pattern(e2, req) == "F."


def test_fresh_engine_rotation_loads_parent_state():
    _, sid, req = _folded_engine()
    e2 = hyb.HybridEngine()
    e2.update_model(model="m", context_length=131072, base_url=LOCAL, api_key="x", provider="custom")
    e2.on_session_start(sid + "-c2", boundary_reason="compression", old_session_id=sid)
    assert _pattern(e2, req) == "F."


def test_new_session_and_resume():
    e, sid, req = _folded_engine()
    e.on_session_reset()                      # /new
    other = f"s-{uuid.uuid4().hex[:12]}"
    e.bind_session_state(session_db=None, session_id=other)
    assert _pattern(e, req) == ".."           # new conversation: full sends again
    e.on_session_reset()                      # /resume the first session
    e.bind_session_state(session_db=None, session_id=sid)
    assert _pattern(e, req) == "F."           # its own fold state comes back


def test_same_id_reset_starts_clean():
    # /reset on the same session id: the old conversation's folds must not
    # come back, so the reset deletes the persisted state, not just memory.
    e, sid, req = _folded_engine()
    state = Path(HOME) / "obs-pack" / sid / hyb.STATE_FILE
    assert state.exists()
    e.on_session_reset()
    e.bind_session_state(session_db=None, session_id=sid)
    assert not state.exists()                 # cleared at the bind
    assert _pattern(e, req) == ".."           # old conversation's folds do not come back
    e2 = make(LOCAL, sid)                      # file rewritten by the clean state only
    assert e2._obs_folded == set() and _pattern(e2, req) == ".."


def test_state_written_only_on_change():
    e, sid, req = _folded_engine()
    state = Path(HOME) / "obs-pack" / sid / hyb.STATE_FILE
    before = state.stat().st_mtime_ns
    for _ in range(20):                          # steady state: nothing new, no rewrites
        assert _pattern(e, req) == "F."
    assert state.stat().st_mtime_ns == before
    e.select_context(_multi_req(["N" * 9000]))  # a new oversized result: state moves
    assert state.stat().st_mtime_ns != before


def test_send_count_capped():
    e = make(LOCAL)
    req = _req("K" * 9000)
    for _ in range(40):
        e.select_context(req)
    assert e._obs_send_counts[e._obs_order[0]] == hyb.SEND_COUNT_CAP
    assert _pattern(e, req) == "F."              # still folds at the right pass
    # A handle frozen at the cap stays eligible once it ages out of the recent 3.
    newer = [f"L{i}-" + "z" * 5000 for i in range(3)]
    e.select_context(_multi_req(["K" * 9000] + newer))
    h = e._obs_order[0]
    assert h not in e._obs_order[-3:] and h in e._obs_folded


def test_live_files_touched_so_prune_spares_them():
    e, sid, req = _folded_engine()
    old = time.time() - 40 * 86400
    d = Path(HOME) / "obs-pack" / sid
    for f in (d / hyb.STATE_FILE, *d.glob("*.txt")):
        os.utime(f, (old, old))
    e._obs_touched.clear()
    e.select_context(req)                        # first pass after a day: touch live files
    fresh = time.time() - 60
    for f in (d / hyb.STATE_FILE, *d.glob("*.txt")):
        assert f.stat().st_mtime > fresh
    hyb._prune_old_archives()
    assert (d / hyb.STATE_FILE).exists() and list(d.glob("*.txt"))


def test_rotation_rewrites_archives_into_child_folder():
    e, sid, req = _folded_engine()
    child = sid + "-child"
    e.on_session_start(child, boundary_reason="compression", old_session_id=sid)
    assert _pattern(e, req) == "F."
    h = e._obs_order[0]
    assert (Path(HOME) / "obs-pack" / child / f"{h}.txt").read_text().startswith("B")
    assert hyb._load(child, h).startswith("B") and hyb._load(sid, h).startswith("B")


def test_state_file_corrupt_or_unsafe_id():
    sid = f"s-{uuid.uuid4().hex[:12]}"
    d = Path(HOME) / "obs-pack" / sid
    d.mkdir(parents=True, exist_ok=True)
    (d / hyb.STATE_FILE).write_text("{not json")
    e = make(LOCAL, sid)
    assert e._obs_order == [] and _pattern(e, _req("C" * 9000)) == ".."
    assert hyb._state_dir("../../etc") is None and hyb._state_dir("a/b") is None
    assert hyb._load_state("../../etc") is None
