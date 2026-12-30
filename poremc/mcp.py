"""MCP stdio tools for planning, executing and inspecting OpenGCMC runs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Literal

from .scheduling import RunStore, _integer, _read


def _launch(store,run,workers,backend):
    args = [sys.executable,'-m','poremc.mcp','--root',str(store.root),
            'work',run,'--backend',backend]
    if workers is not None:
        args.extend(['--workers',str(workers)])
    logs = store.root/'runs'/run
    logs.mkdir(parents=True,exist_ok=True)
    with (logs/'controller.log').open('ab') as log:
        subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                         start_new_session=True,close_fds=True)


def create_server(store,input_directory='.',backend='local',workers=None):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError('Install opengcmc[mcp] to serve MCP tools') from exc
    server = FastMCP('OpenGCMC')
    if workers is not None:
        _integer(workers,'workers')
    if backend not in ('local','slurm'):
        raise ValueError('backend must be local or slurm')

    @server.tool()
    def opengcmc_plan(config: dict, pressure_pa: list[float] | None = None,
                      reservoirs: list[dict] | None = None, count_windows: list[dict] | None = None,
                      replicas: int = 4,
                      block_steps: int | None = None, count_mcse: float | None = None,
                      log_selectivity_mcse: float | None = None,
                      host_residual_mlp: dict | Literal[False] | None = None,
                      host_grid_policy: Literal['auto', 'input'] = 'input',
                      dft_reference: dict | None = None,
                      mlp: dict | Literal[False] | None = None,
                      sampling_policy: Literal['auto', 'input'] = 'auto') -> dict[str, Any]:
        """Prepare an isotherm or harmonic count windows for a free-energy profile.

        Optionally freeze an inline host residual MLP or a {"file": "model.json"}
        reference under the server input directory. Omit the override to use the
        deck's settings. Pass false to disable an MLP specified in the deck.

        Auto can tune one reference grid for an eligible isotherm with at least
        five distinct positive pressures. The default uses the deck's grid.

        sampling_policy='auto' uses delayed CPU sampling for eligible rigid guests
        at 0 < P <= 1 bar and screens higher loadings for Dense or Dense-Ewald.
        Use 'input' to pin the original sampler.

        dft_reference sets optional reference levels by pure species or exact
        mixture. The selected levels describe separate DFT reference calculations.
        mlp selects a whole-box target from the server's trusted registry.
        Pass false for classical sampling.
        """
        return store.plan(config,base_directory=input_directory,pressure_pa=pressure_pa,reservoirs=reservoirs,
                          count_windows=count_windows,replicas=replicas,block_steps=block_steps,count_mcse=count_mcse,
                          log_selectivity_mcse=log_selectivity_mcse,host_residual_mlp=host_residual_mlp,
                          host_grid_policy=host_grid_policy,dft_reference=dft_reference,mlp=mlp,
                          sampling_policy=sampling_policy)

    @server.tool()
    def opengcmc_submit(plan_id: str, seed: int, idempotency_key: str) -> dict[str, Any]:
        """Submit an immutable calculation plan and return its durable run ID."""
        submission = store.submit(plan_id,seed,idempotency_key)
        if submission['created'] or store.status(submission['run_id'])['status']=='queued':
            _launch(store,submission['run_id'],workers,backend)
        return submission

    @server.tool()
    def opengcmc_status(run_id: str) -> dict[str, Any]:
        """Report committed steps, completed blocks and chain states."""
        return store.status(run_id)

    @server.tool()
    def opengcmc_result(run_id: str) -> dict[str, Any]:
        """Read aggregated observables and the contributing sample artifacts."""
        return store.result(run_id)

    @server.tool()
    def opengcmc_cancel(run_id: str) -> dict[str, Any]:
        """Cancel further work and retain committed data."""
        return store.cancel(run_id)

    @server.tool()
    def opengcmc_resume(run_id: str) -> dict[str, Any]:
        """Restart missing work from the last committed checkpoints."""
        state = store.resume(run_id)
        if state['status'] in ('queued','running'):
            _launch(store,run_id,workers,backend)
        return state

    return server


def main(argv=None):
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default=os.environ.get('OPENGCMC_RUN_DIRECTORY','opengcmc-runs'))
    p.add_argument('--mlp-registry',metavar='FILE',help='trusted local registry of atomistic checkpoints')
    sub = p.add_subparsers(dest='action',required=True)
    serve = sub.add_parser('serve')
    serve.add_argument('--input-directory',default='.')
    serve.add_argument('--backend',choices=('local','slurm'),default='local')
    serve.add_argument('--workers',type=int,help='local default is one, or up to 96 CUDA Dense replicas')
    work = sub.add_parser('work')
    work.add_argument('run_id')
    work.add_argument('--backend',choices=('local','slurm'),default='local')
    work.add_argument('--workers',type=int,help='local default is one, or up to 96 CUDA Dense replicas')
    work.add_argument('--partition')
    array = sub.add_parser('array-item')
    array.add_argument('manifest')
    submit = sub.add_parser('submit')
    submit.add_argument('input')
    submit.add_argument('--seed',type=int,required=True)
    submit.add_argument('--key',required=True)
    points = submit.add_mutually_exclusive_group()
    points.add_argument('--pressure-pa',type=float,nargs='+')
    points.add_argument('--reservoirs-json', metavar='FILE',
                        help='JSON array of reservoirs, including point-specific fugacity coefficients')
    submit.add_argument('--replicas',type=int,default=4)
    submit.add_argument('--count-mcse', type=float, help='target standard error for each species count')
    submit.add_argument('--log-selectivity-mcse', type=float, help='target standard error for log selectivity in a binary mixture')
    submit.add_argument('--block-steps',type=int,help='fixed checkpoint interval, default 10000 or 200000 for selected Dense points')
    submit.add_argument('--host-grid-policy', choices=('auto', 'input'), default='input',
                        help='tune eligible isotherms or use the grid from the input deck')
    submit.add_argument('--sampling-policy', choices=('auto', 'input'), default='auto',
                        help='choose low-pressure CPU defaults and screen Dense per reservoir or keep the input sampler')
    mlp = submit.add_mutually_exclusive_group()
    mlp.add_argument('--host-residual-mlp',metavar='FILE',
                     help='freeze an MLP model JSON file relative to the input deck')
    mlp.add_argument('--no-host-residual-mlp',dest='host_residual_mlp',action='store_const',const=False,
                     help='disable an MLP specified in the input deck')
    target = submit.add_mutually_exclusive_group()
    target.add_argument('--mlp-policy',metavar='FILE',help='replace the deck atomistic MLP policy')
    target.add_argument('--no-mlp',action='store_true',help='use the classical target instead of atomistic MLP')
    for action in ('status','result','cancel','resume'):
        sub.add_parser(action).add_argument('run_id')
    args = p.parse_args(argv)
    if args.action=='array-item':
        from .slurm import run_array_item
        run_array_item(args.manifest)
        return 0
    store = RunStore(args.root,mlp_registry=args.mlp_registry)
    if args.action=='serve':
        create_server(store,args.input_directory,args.backend,args.workers).run(transport='stdio')
        return 0
    if args.action=='work':
        start=time.perf_counter()
        if args.backend=='slurm':
            from .slurm import run_slurm
            answer=run_slurm(store,args.run_id,1 if args.workers is None else args.workers,partition=args.partition)
        else:
            answer=store.run_local(args.run_id,args.workers)
        answer['controller_wall_seconds']=time.perf_counter()-start
    elif args.action=='submit':
        path=Path(args.input).resolve()
        model = args.host_residual_mlp
        if isinstance(model, str):
            model = {'file': model}
        policy = False if args.no_mlp else _read(args.mlp_policy) if args.mlp_policy else None
        plan=store.plan(_read(path),base_directory=path.parent,pressure_pa=args.pressure_pa,
                        reservoirs=_read(args.reservoirs_json) if args.reservoirs_json else None,
                        replicas=args.replicas,block_steps=args.block_steps,host_residual_mlp=model,
                        count_mcse=args.count_mcse,log_selectivity_mcse=args.log_selectivity_mcse,
                        host_grid_policy=args.host_grid_policy,mlp=policy,sampling_policy=args.sampling_policy)
        answer=store.submit(plan['plan_id'],args.seed,args.key)
        for key in ('dft_references','mlp_models','sampling_policy'):
            if key in plan:
                answer[key] = plan[key]
    else:
        answer=getattr(store,args.action)(args.run_id)
    print(json.dumps(answer,indent=2,allow_nan=False))
    return 0 if answer.get('status')!='failed' else 1


if __name__=='__main__':
    raise SystemExit(main())
