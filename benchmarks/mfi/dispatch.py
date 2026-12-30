"""Run the three-pressure MFI dispatch test over MCP stdio."""

import argparse
import asyncio
import json
import os
import platform
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from poremc import __version__


async def collect(args):
    engine = Path(__file__).resolve().parents[2]
    model = Path(__file__).with_name("mfi_source.json")
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        x for x in (str(engine), env.get("PYTHONPATH")) if x
    )
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "poremc.mcp",
            "--root",
            str(dest / "runstore"),
            "serve",
            "--input-directory",
            str(model.parent),
            "--backend",
            "local",
            "--workers",
            "4",
        ],
        env=env,
    )
    messages = []

    async def call(session, name, arguments):
        ans = await session.call_tool(name, arguments)
        if ans.isError:
            raise RuntimeError(f"{name}: {ans.content}")
        result = ans.structuredContent
        if result is None:
            result = json.loads(ans.content[0].text)
        messages.append({"tool": name, "result": result})
        return result

    started = time.perf_counter()
    with (dest / "stdio_server.log").open("w") as error_log:
        async with stdio_client(params, errlog=error_log) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                plan = await call(
                    session,
                    "opengcmc_plan",
                    {
                        "config": json.loads(model.read_text()),
                        "pressure_pa": [20000, 100000, 500000],
                        "replicas": 4,
                        "block_steps": 12000,
                        "count_mcse": 0.20,
                        "log_selectivity_mcse": 0.10,
                    },
                )
                request = {
                    "plan_id": plan["plan_id"],
                    "seed": 9918392,
                    "idempotency_key": "mfi-cpu-dispatch",
                }
                job = await call(session, "opengcmc_submit", request)
                duplicate = await call(session, "opengcmc_submit", request)
                run_id = job["run_id"]
                if duplicate != {"run_id": run_id, "created": False}:
                    raise RuntimeError(f"Duplicate call created a new job: {duplicate}")
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    state = await call(session, "opengcmc_status", {"run_id": run_id})
                    if state["status"] in {"completed", "failed", "cancelled"}:
                        break
                    await asyncio.sleep(0.2)
                result = await call(session, "opengcmc_result", {"run_id": run_id})
                if (
                    result["status"] != "completed"
                    or result["blocks"] != 24
                    or result["chains"] != {"completed": 12}
                ):
                    raise RuntimeError(f"Incomplete MCP run {result}")
    result.update(
        repeated_submission=duplicate,
        measured_wall_s=time.perf_counter() - started,
        platform=platform.platform(),
        version=__version__,
    )
    (dest / "dispatch.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (dest / "mcp_transcript.json").write_text(
        json.dumps(messages, indent=2, allow_nan=False) + "\n"
    )
    print(
        result["blocks"],
        "committed blocks. Precision by pressure",
        [point["precision_met"] for point in result["points"]],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    asyncio.run(collect(p.parse_args()))


if __name__ == "__main__":
    main()
