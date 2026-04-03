# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = [
#     "agent-client-protocol",
#     "anthropic",
# ]
# ///
"""
ACP Demo — spawns the Claude agent and client in-process (no subprocess) using
spawn_agent_process so you can run the full stack with a single:

    python demo.py
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
from pathlib import Path


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


async def main() -> int:
    root = Path(__file__).resolve().parent

    # Dynamically load agent and client modules
    agent_mod = _load_module(root / "claude_acp_agent.py", "claude_acp_agent")
    client_mod = _load_module(root / "acp_client.py", "acp_client")

    from acp import PROTOCOL_VERSION, spawn_agent_process
    from acp.schema import ClientCapabilities, Implementation

    client_impl = client_mod.InteractiveClient()

    env = os.environ.copy()
    # Ensure ANTHROPIC_API_KEY is forwarded
    if "ANTHROPIC_API_KEY" not in env:
        print("Warning: ANTHROPIC_API_KEY not set – Claude calls will fail.", file=sys.stderr)

    async with spawn_agent_process(
        client_impl,
        sys.executable,
        str(root / "claude_acp_agent.py"),
        env=env,
    ) as (conn, process):
        await conn.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(),
            client_info=Implementation(
                name="demo-client",
                title="Demo Client",
                version="1.0.0",
            ),
        )
        session = await conn.new_session(mcp_servers=[], cwd=str(root))
        await client_mod.chat_loop(conn, session.session_id, client_impl)

    return process.returncode or 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
