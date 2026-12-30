import copy
import json
from pathlib import Path

import numpy as np
import pytest

from poremc.cli import construct_case
from poremc.scheduling import RunStore, _read, run_block


def _ideal():
    return {
        'temperature_K':298.,'cell_A':[20,20,20],
        'species':[{'name':m,'sigma':[0.],'epsilon':[0.]} for m in ('A','B')],
        'potential':{'kind':'classical','cutoff_A':8.},
        'reservoir':{'pressure_Pa':1e6,'mole_fractions':[.4,.6]},
        'sampling':{'driver':'cpp','steps':1200,'burnin':150,'sample_every':10,'trials':1,
                    'record_energy':False}
    }


def _host_mlp():
    return {
        'schema':'poremc-host-mlp-v1',
        'species':{'A':{
            'input_weights':[[[1.5,0.,0.,0.,0.,0.]]],
            'hidden_bias':[[.3]],
            'output_weights':[[160.]],
            'output_bias_K':[15.],
            'cap_K':200.,
        }},
    }


def test_scheduler_mlp_is_optional_and_incompatible_plans_fail_early(tmp_path):
    store=RunStore(tmp_path/'runs')
    case=_ideal()
    case['sampling'].update(sampling_mode='delayed',host_grid_mesh=4)
    baseline=store.plan(case)
    assert baseline['host_residual_mlp_enabled'] is False
    case['sampling']['host_residual_mlp']=_host_mlp()
    enabled=store.plan(case)
    assert enabled['host_residual_mlp_enabled'] is True
    assert enabled['plan_id']!=baseline['plan_id']
    assert store.plan(case,host_residual_mlp=False)==baseline
    assert case['sampling']['host_residual_mlp']==_host_mlp()

    with pytest.raises(ValueError,match='host_residual_mlp'):
        store.plan(case,host_residual_mlp=True)
    with pytest.raises(ValueError,match='unknown species'):
        store.plan(case,host_residual_mlp={**_host_mlp(),'species':{'missing':_host_mlp()['species']['A']}})
    with pytest.raises(ValueError,match='inside the input directory'):
        store.plan(case,base_directory=tmp_path,host_residual_mlp={'file':'../model.json'})
    case['sampling']['sampling_mode']='exact'
    with pytest.raises(ValueError,match='delayed'):
        store.plan(case)


@pytest.mark.parametrize('backend',['local','slurm'])
def test_scheduled_mlp_survives_missing_source_model_and_resumes(tmp_path,monkeypatch,backend):
    from poremc import slurm

    store=RunStore(tmp_path/'runs')
    case=_ideal()
    case['sampling'].update(sampling_mode='delayed',host_grid_mesh=4,steps=240,burnin=30,
                            record_energy=True)
    model=_host_mlp()
    path=tmp_path/'model.json'
    path.write_text(json.dumps(model),encoding='utf-8')
    plan=store.plan(case,base_directory=tmp_path,host_residual_mlp={'file':path.name},
                    replicas=1,block_steps=120)
    assert plan==store.plan(case,host_residual_mlp=model,replicas=1,block_steps=120)
    run=store.submit(plan['plan_id'],4251,'mlp')['run_id']
    assert store.status(run)['host_residual_mlp_enabled'] is True
    path.unlink()

    if backend=='local':
        assert store.run_local(run)['status']=='completed'
    else:
        import shlex

        def fake_slurm(*command):
            assert command[0]=='sbatch'
            assert '--gres=gpu:1' not in command
            manifest=Path(shlex.split(command[-1])[-1])
            wave=_read(manifest)
            assert wave['tickets'][0]['plan']['config']['sampling']['host_residual_mlp']==model
            monkeypatch.setenv('SLURM_ARRAY_TASK_ID','0')
            slurm.run_array_item(manifest)
            return '4125'

        monkeypatch.setattr(slurm,'_command',fake_slurm)
        assert slurm.run_slurm(store,run)['status']=='completed'
    result=store.result(run)
    assert result['host_residual_mlp_enabled'] is True
    rows=[_read(path) for path in result['artifacts']]
    checkpoints=[_read(Path(path).with_name('checkpoint.json')) for path in result['artifacts']]
    assert [cp['step_count'] for cp in checkpoints]==[150,270]
    for row,cp in zip(rows,checkpoints,strict=True):
        assert cp['acceleration_options']['host_residual_mlp']==model
        assert row['kernel_profile']['acceleration']['host_mlp']['species']==[
            {'index':0,'width':1,'cap_K':200.},
        ]

    seed=int(np.random.SeedSequence([4251,0,0]).generate_state(1,dtype=np.uint64)[0])
    case['sampling'].update(host_residual_mlp=model,seed=seed)
    sim,options,*_=construct_case(case)
    with sim:
        direct=sim.run(**options)
        uninterrupted=sim.checkpoint()
    assert sum((row['sample_steps'] for row in rows),[])==direct['sample_steps']
    assert sum((row['counts'] for row in rows),[])==direct['counts']
    assert checkpoints[-1]['particles']==uninterrupted['particles']


def test_scheduler_rebuilds_adaptive_reference_across_blocks(tmp_path):
    case = _ideal()
    case['sampling'].update(sampling_mode='delayed', host_grid_mesh=4, steps=240, burnin=30,
                            host_grid_adaptive={'tolerance_K': 30., 'max_depth': 1})
    store = RunStore(tmp_path/'runs')
    plan = store.plan(case, replicas=1, block_steps=120)
    run = store.submit(plan['plan_id'], 1684, 'amr')['run_id']
    assert store.run_local(run)['status'] == 'completed'
    result = store.result(run)
    assert result['blocks'] == 2
    for artifact in result['artifacts']:
        block = _read(artifact)
        grid = block['kernel_profile']['acceleration']['host_grid']
        assert grid['layout'] == 'adaptive-octree'
        checkpoint = _read(Path(artifact).with_name('checkpoint.json'))
        options = checkpoint['acceleration_options']
        assert options['host_grid_adaptive'] == {
            'tolerance_K': 30., 'max_depth': 1, 'repulsion_kBT': 10.,
        }
        assert options['host_field_cache'] is None


def _grid_case():
    case = _ideal()
    case['host'] = {'positions_A': [[2., 4., 6.]], 'sigma_A': 3., 'epsilon_K': 150.}
    case['reservoir']['pressure_Pa'] = 8e5
    case['sampling'].update(sampling_mode='delayed', host_grid_mesh=8, steps=120, burnin=20)
    return case


def test_isotherm_tunes_once_and_resumes_with_the_frozen_grid(tmp_path, monkeypatch):
    from poremc import grid_tuning

    case = _grid_case()
    original = copy.deepcopy(case)
    pressures = [5e5, 1e5, 3e5, 2e5, 4e5]
    mesh = [4, 4, 4]
    adaptive = {'layout': 'hybrid', 'max_depth': 1, 'tolerance_K': 25., 'repulsion_kBT': 10.}
    selection = {'mesh': mesh, 'adaptive': adaptive}
    pilot_pressures = []

    def tune(config, base_directory='.', **options):
        pilot_pressures.append(config['reservoir']['pressure_Pa'])
        assert config['reservoir']['mole_fractions'] == original['reservoir']['mole_fractions']
        frozen = copy.deepcopy(config)
        frozen['sampling'].update(host_grid_mesh=mesh, host_grid_adaptive=adaptive)
        return frozen, {'status': 'selected', 'selected': selection}

    monkeypatch.setattr(grid_tuning, 'tune_host_grid', tune)
    store = RunStore(tmp_path)
    plan = store.plan(case, pressure_pa=pressures, replicas=1, block_steps=60, host_grid_policy='auto')
    assert plan['host_grid_tuning']['status'] == 'selected'
    assert plan['host_grid_tuning']['selected'] == selection
    assert case == original

    # Plan lookup and checkpoint resume must both work after reopening the store.
    store = RunStore(tmp_path)
    assert store.plan(case, pressure_pa=pressures, replicas=1, block_steps=60, host_grid_policy='auto') == plan
    assert pilot_pressures == [3e5]
    run = store.submit(plan['plan_id'], 42951, 'tuned-isotherm')['run_id']
    first = store.claim(run)
    assert first['plan']['config']['reservoir'] == original['reservoir']
    run_block(first)
    assert store.finish(first)
    assert store.cancel(run)['status'] == 'cancelled'
    store = RunStore(tmp_path)
    store.resume(run)
    assert store.run_local(run, workers=2)['status'] == 'completed'
    result = store.result(run)
    assert [point['reservoir']['pressure_Pa'] for point in result['points']] == pressures
    assert len(result['artifacts']) == 2 * len(pressures)
    for i, path in enumerate(result['artifacts']):
        options = _read(Path(path).with_name('checkpoint.json'))['acceleration_options']
        assert options['host_grid_mesh'] == mesh
        assert options['host_grid_adaptive'] == adaptive
        assert options['host_field_cache'] is None
        assert _read(path)['sample_steps'] == list(range(30 + 60 * (i % 2), 81 + 60 * (i % 2), 10))
    assert pilot_pressures == [3e5]


@pytest.mark.parametrize('pressures,policy', [
    ([1e5, 2e5], 'auto'),
    ([1e5, 2e5, 3e5, 4e5, 4e5], 'auto'),
    ([1e5, 2e5, 3e5, 4e5, 5e5], 'input'),
])
def test_screening_or_explicit_input_keeps_the_original_grid(tmp_path, monkeypatch, pressures, policy):
    from poremc import grid_tuning

    def unexpected_pilot(*args, **kwargs):
        pytest.fail('this workload should keep the input grid')

    monkeypatch.setattr(grid_tuning, 'tune_host_grid', unexpected_pilot)
    store = RunStore(tmp_path)
    case = _grid_case()
    plan = store.plan(case, pressure_pa=pressures, host_grid_policy=policy, replicas=1)
    assert 'host_grid_tuning' not in plan
    run = store.submit(plan['plan_id'], 42952, 'screening')['run_id']
    sampling = store.claim(run)['plan']['config']['sampling']
    assert sampling['host_grid_mesh'] == 8
    assert 'host_grid_adaptive' not in sampling


def test_isotherm_keeps_the_original_grid_when_pilot_falls_back(tmp_path, monkeypatch):
    from poremc import grid_tuning

    def tune(config, base_directory='.', **options):
        frozen = copy.deepcopy(config)
        frozen['sampling']['host_grid_mesh'] = [64, 64, 64]
        return frozen, {'status': 'fallback', 'selected': {'mesh': [64, 64, 64]}}

    monkeypatch.setattr(grid_tuning, 'tune_host_grid', tune)
    store = RunStore(tmp_path)
    plan = store.plan(_grid_case(), pressure_pa=[1e5, 2e5, 3e5, 4e5, 5e5], replicas=1, host_grid_policy='auto')
    decision = plan['host_grid_tuning']
    assert decision['status'] == 'fallback'
    assert decision['selected'] == {'mesh': [8, 8, 8]}
    assert _read(tmp_path / decision['report'])['selected'] == {'mesh': [64, 64, 64]}
    run = store.submit(plan['plan_id'], 42953, 'fallback')['run_id']
    assert store.claim(run)['plan']['config']['sampling']['host_grid_mesh'] == 8


def test_scheduler_resumes_committed_blocks_without_duplicate_samples(tmp_path):
    store=RunStore(tmp_path)
    case=_ideal()
    plan=store.plan(case,pressure_pa=[2e5,4e5,6e5,8e5,1e6,1.2e6,1.4e6,1.6e6],
                    replicas=4,block_steps=400)
    first=store.submit(plan['plan_id'],81531,'request')
    run=first['run_id']
    assert not store.submit(plan['plan_id'],81531,'request')['created']
    with pytest.raises(ValueError,match='different calculation'):
        store.submit(plan['plan_id'],81532,'request')
    old=store.claim(run,lease_seconds=0)
    new=store.claim(run)
    assert new['generation']!=old['generation']
    run_block(new)
    run_block(old)
    assert store.finish(new) and not store.finish(old) and not store.finish(new)
    in_flight=store.claim(run)
    assert store.cancel(run)['status']=='cancelled'
    assert store.claim(run) is None
    run_block(in_flight)
    assert not store.finish(in_flight)
    store.resume(run)
    assert store.run_local(run,workers=4)['status']=='completed'
    summary=store.result(run)
    assert summary['chains']=={'completed':32}
    assert len(summary['artifacts'])==summary['blocks']==96
    assert summary['latest_checkpoint_step']==1350
    rows=[_read(p) for p in summary['artifacts'][:3]]
    assert rows[0]['sample_steps']+rows[1]['sample_steps']+rows[2]['sample_steps']==list(range(160,1351,10))
    case['sampling']['seed']=new['seed']
    case['reservoir']['pressure_Pa']=2e5
    sim,options,*_=construct_case(case)
    with sim:
        direct=sim.run(**options)
    np.testing.assert_array_equal(sum((r['counts'] for r in rows),[]),direct['counts'])


def test_slurm_array_records_the_same_durable_blocks(tmp_path,monkeypatch):
    from poremc import slurm

    store=RunStore(tmp_path/'runs')
    plan=store.plan(_ideal(),replicas=2,block_steps=600)
    run=store.submit(plan['plan_id'],71,'slurm_test')['run_id']
    submissions=[]

    def fake_slurm(*command):
        assert command[0]=='sbatch'
        import shlex
        job_name=next(x.split('=',1)[1] for x in command if x.startswith('--job-name='))
        manifest=Path(shlex.split(command[-1])[-1])
        wave=_read(manifest)
        assert wave['name']==job_name
        assert '--array=0-1%2' in command
        if not submissions:
            # Lose the command response after Slurm accepted the array.
            for i in range(2):
                monkeypatch.setenv('SLURM_ARRAY_TASK_ID',str(i))
                slurm.run_array_item(manifest)
            submissions.append('3210')
            raise RuntimeError('lost Slurm receipt')
        for i in range(2):
            monkeypatch.setenv('SLURM_ARRAY_TASK_ID',str(i))
            slurm.run_array_item(manifest)
        submissions.append('3211')
        return '3211'

    monkeypatch.setattr(slurm,'_command',fake_slurm)
    monkeypatch.setattr(slurm,'_known_job',lambda _: '3210')
    with pytest.raises(RuntimeError,match='lost Slurm receipt'):
        slurm.run_slurm(store,run,workers=2)
    assert slurm.run_slurm(store,run,workers=2)['status']=='completed'
    assert store.result(run)['blocks']==4
    assert submissions==['3210','3211']


def test_count_window_checkpoint_and_reweighting(tmp_path):
    case=_ideal()
    case['potential']={'kind':'zero'}
    case['reservoir']={'activities_A3_inverse':[2/8000,0.]}
    case['sampling'].update(driver='python',steps=16000,burnin=400)
    store=RunStore(tmp_path)
    windows=[{'coefficients':[1,0],'center':x,'stiffness':.3} for x in (1.,4.)]
    plan=store.plan(case,replicas=2,block_steps=8000,count_windows=windows)
    run=store.submit(plan['plan_id'],906,'windows')['run_id']
    assert store.run_local(run,workers=2)['status']=='completed'
    result=store.result(run)['free_energy_kT']
    assert result['status']=='point_estimate' and result['overlap_gap']>.01
    mean=np.asarray(result['coordinate'])@np.asarray(result['probability'])
    assert mean==pytest.approx(2.,abs=.15)


def test_mcp_stdio_submits_and_reads_mixture_results(tmp_path):
    import asyncio
    import os
    import sys

    pytest.importorskip('mcp')
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def scenario():
        server=StdioServerParameters(command=sys.executable,args=['-m','poremc.mcp','--root',
                                   str(tmp_path),'serve','--workers','2'],
                                   env={'PYTHONPATH':os.environ['PYTHONPATH']} if 'PYTHONPATH' in os.environ else None)
        async with stdio_client(server) as (read,write), ClientSession(read,write) as session:
            await session.initialize()
            tools={tool.name for tool in (await session.list_tools()).tools}
            assert {'opengcmc_submit','opengcmc_resume','opengcmc_cancel'} <= tools

            async def call(name,**args):
                result=await session.call_tool(f'opengcmc_{name}',args)
                assert not result.isError,result.content
                return result.structuredContent

            config=_ideal()
            config['sampling'].update(sampling_mode='delayed',host_grid_mesh=4)
            plan=await call('plan',config=config,replicas=2,block_steps=600,host_residual_mlp=_host_mlp())
            assert plan['host_residual_mlp_enabled'] is True
            submitted=await call('submit',plan_id=plan['plan_id'],seed=935,idempotency_key='stdio')
            run=submitted['run_id']
            while True:
                progress=await call('status',run_id=run)
                if progress['status']=='completed':
                    break
                assert progress['status'] in ('queued','running'),progress
                await asyncio.sleep(.05)
            result=await call('result',run_id=run)
            assert result['blocks']==4 and len(result['points'])==1
            assert result['host_residual_mlp_enabled'] is True
            assert set(result['points'][0]['counts_per_cell'])=={'A','B'}

    asyncio.run(asyncio.wait_for(scenario(),timeout=30))
