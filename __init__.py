"""hybrid-context: one Hermes context engine combining two pieces.

1. ObservationPack (obs-pack, kjames2001; design from NVIDIA SoL-Pi, MIT,
   https://github.com/NVlabs/SoL-Pi): every request, tool results over 4 KB are
   archived to disk and, after two full sends, replaced by a head/tail excerpt
   plus a handle the agent can read back with ``obs_recall``.
2. Compaction routing: when the session's model endpoint is local (Hermes's own
   ``is_local_endpoint``: loopback, RFC-1918, Tailscale CGNAT, bare hostnames),
   the summary is the deterministic vcc projection (hermes-vcc-engine by
   danbiocchi, Apache-2.0, https://github.com/danbiocchi/hermes-vcc-engine,
   vendored unmodified under ``vcc/`` at commit 31ee4fe). Otherwise the stock
   Hermes LLM summary runs.

Enable with top-level ``context.engine: hybrid`` in config.yaml.
"""

__version__ = "0.1.0"


def register(ctx) -> None:
    from .engine import HybridEngine

    ctx.register_context_engine(HybridEngine())
