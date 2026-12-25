"""Tests for hybrid-context. Runs against a real Hermes checkout; no network, LLM calls stubbed."""
import importlib.util
import json
import os
import sys
import tempfile
import types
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


def make(base_url):
    e = hyb.HybridEngine()
    e.update_model(model="m", context_length=131072, base_url=base_url, api_key="x", provider="custom")
    e.bind_session_state(session_db=None, session_id="s-test")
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


def test_recent_handles_eventually_fold():
    e = make(LOCAL)
    bigs = [f"R{i}-" + chr(ord("a") + i) * 5000 for i in range(4)]
    req = _multi_req(bigs)
    assert e.select_context(req) is None
    assert e.select_context(req) is None
    out = e.select_context(req)  # pass 3: only the oldest folds
    assert out[2]["content"].startswith("[ObservationPack:") and out[5]["content"] == bigs[3]
    for _ in range(2):  # passes 4-5: recent 3 still inside the horizon
        out = e.select_context(req)
        assert out[5]["content"] == bigs[3]
    e._obs_fold_offset = 0  # isolate the pass-6 stride check from earlier rotation
    out = e.select_context(req)  # pass 6: all eligible, stride folds first 3
    assert sum(1 for m in out if m["content"].startswith("[ObservationPack:")) == 3
    assert out[5]["content"] == bigs[3]
    out = e.select_context(req)  # pass 7: rotation reaches the deferred handle
    assert out[5]["content"].startswith("[ObservationPack:")
    assert e.get_status()["obs_pack_projected"] == 4


def test_stride_rotates_across_passes():
    e = make(LOCAL)
    bigs = [f"S{i}-" + chr(ord("a") + i) * 5000 for i in range(7)]
    req = _multi_req(bigs)
    for _ in range(5):  # passes 1-5: only the 4 oldest are eligible
        e.select_context(req)
    e._obs_fold_offset = 0  # isolate the pass-6 stride check from earlier rotation
    out = e.select_context(req)  # pass 6: all 7 eligible, stride folds first 3
    assert [m["content"].startswith("[ObservationPack:") for m in out[2:]] == \
        [True, True, True, False, False, False, False]
    out = e.select_context(req)  # pass 7: rotation folds the next 3
    assert [m["content"].startswith("[ObservationPack:") for m in out[2:]] == \
        [False, False, False, True, True, True, False]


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
