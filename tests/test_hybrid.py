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
    assert e.select_context(req) is None          # send 1: full
    assert e.select_context(req) is None          # send 2: full
    out = e.select_context(req)                   # send 3: packed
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
    for _ in range(3):
        out = e.select_context(req)
    handle = out[2]["content"].split("handle=")[1].split()[0]
    e.bind_session_state(session_db=None, session_id="s-rotated")
    assert json.loads(e.handle_tool_call("obs_recall", {"handle": handle}))["total_length"] == 5000


def test_status():
    st = make(LOCAL).get_status()
    assert st["hybrid_route"] == "vcc (local)" and "obs_pack_archived" in st and "vcc_runs" in st
