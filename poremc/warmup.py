"""Calibrate a fixed GCMC warm-up from separate empty and preloaded pilots."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import math
from numbers import Integral, Real
from threading import Lock
from time import perf_counter

import numpy as np

from .cli import clean_json, construct_case
from .statistics import chain_mean_interval


_CHAINS = 4
_MIN_ESS = 30.
_MAX_RHAT = 1.05
_PILOT_MCSE_RATIO = 3.


def _int(value, name, minimum, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < minimum or (maximum is not None and value > maximum)):
        raise ValueError(f'invalid {name}')
    return int(value)


def _positive(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f'{name} must be positive and finite')
    return float(value)


def _pilot_states(config, preloads):
    if preloads is None:
        start = config.get('initial_particles')
        preloads = [start] if start else []
    if (not isinstance(preloads, (tuple, list)) or len(preloads) > 2
            or any(not isinstance(state, list) or not state for state in preloads)):
        raise ValueError('preloads must contain one or two nonempty initial_particles lists')
    return ([], preloads[0], [], preloads[-1]) if preloads else None


def _observable_metrics(trace, observables):
    metrics = {}
    for name, target, columns, minima in observables:
        series = trace[:, :, columns[0]] if minima is None else np.all(trace[:, :, columns] >= minima, axis=2)
        stats = chain_mean_interval(series)
        empty, preloaded = series[::2].mean(), series[1::2].mean()
        delta = abs(empty - preloaded)
        mcse = stats['mcse']
        quality = (math.isfinite(mcse) and mcse <= _PILOT_MCSE_RATIO * target
                   and stats['ess'] >= _MIN_ESS and stats['rank_split_rhat'] <= _MAX_RHAT)
        balanced = bool(quality and delta <= max(2. * target, 3. * mcse))
        metrics[name] = {**stats, 'target_mcse': target, 'empty_mean': float(empty),
                         'preloaded_mean': float(preloaded), 'start_mean_difference': float(delta),
                         'supported': balanced}
    return metrics


def _stable(previous, current):
    if not previous or not current:
        return False
    for key, now in current.items():
        earlier = previous[key]
        if not now['supported'] or not earlier['supported']:
            return False
        shifts = abs(now['mean'] - earlier['mean'])
        allowance = max(2. * now['target_mcse'], 3. * math.hypot(now['mcse'], earlier['mcse']))
        if shifts > allowance:
            return False
    return True


def calibrate_warmup(config, base_directory='.', *, preloads=None, pilot_seed=20261209,
                     block_steps=10000, max_blocks=8, sample_every=50, count_mcse=.2,
                     joint_min_counts=None, joint_mcse=.025, workers=1):
    """Return a deck with frozen burn-in and a diagnostic report from disjoint pilots."""
    started=perf_counter()
    frozen=deepcopy(config)
    sampling=frozen.get('sampling', {})
    if (sampling.get('driver') != 'cpp' or sampling.get('reciprocal_method', 'direct') != 'direct'
            or sampling.get('short_range_backend', 'cpu') != 'cpu'
            or sampling.get('reciprocal_backend', 'cpu') != 'cpu'
            or sampling.get('adapt', False)):
        raise ValueError('warm-up calibration requires the fixed C++ CPU direct sampler')
    baseline=_int(sampling.get('burnin',1000),'input burn-in',0)
    production_seed=_int(sampling.get('seed',12345),'production seed',0,2**64-1)
    pilot_seed=_int(pilot_seed,'pilot seed',0,2**64-1)
    block_steps=_int(block_steps,'pilot block length',1)
    sample_every=_int(sample_every,'pilot sampling interval',1)
    max_blocks=_int(max_blocks,'max_blocks',2)
    workers=_int(workers,'workers',1,_CHAINS)
    if block_steps % sample_every or block_steps // sample_every < 4:
        raise ValueError('a pilot block needs at least four equally spaced draws')
    steps_limit=min(max_blocks,(baseline-1)//block_steps)
    n_species=len(config['species'])
    if isinstance(count_mcse,(tuple,list)):
        if len(count_mcse)!=n_species:
            raise ValueError('specify one count MCSE target per species')
        targets=[_positive(v,'count MCSE') for v in count_mcse]
    else:
        targets=[_positive(count_mcse,'count MCSE')]*n_species
    if joint_min_counts is not None:
        if not isinstance(joint_min_counts,(list,tuple)) or len(joint_min_counts)!=n_species:
            raise ValueError('joint_min_counts must contain one nonnegative threshold per species')
        minimums=[_int(v,'joint occupancy threshold',0) for v in joint_min_counts]
        if not any(minimums):
            raise ValueError('joint occupancy needs a positive threshold')
        joint_mcse=_positive(joint_mcse,'joint MCSE')
    else:
        minimums=None
    starts=_pilot_states(config,preloads)
    report={'status':'fallback','reason':'inadequate_pilot_diagnostics',
            'original_burnin':baseline,'selected_burnin':baseline,'pilot_seed':pilot_seed,
            'production_seed':production_seed,'block_steps':block_steps,'sample_every':sample_every,
            'maximum_blocks':max_blocks,'minimum_pilot_ess':_MIN_ESS,'maximum_pilot_rhat':_MAX_RHAT,
            'pilot_mcse_ratio':_PILOT_MCSE_RATIO,'blocks':[],'pilot_wall_s':0.}
    if starts is None or steps_limit < 2:
        report['reason']='missing_preload' if starts is None else 'input_burnin_already_short'
        report['pilot_wall_s']=perf_counter()-started
        return frozen,report

    rng=np.random.default_rng(pilot_seed)
    seeds=[]
    while len(seeds)<_CHAINS:
        seed=int(rng.integers(0,2**64,dtype=np.uint64))
        if seed!=production_seed and seed not in seeds:
            seeds.append(seed)
    report['replica_seeds']=seeds

    with ExitStack() as stack:
        ownership=Lock()

        def build(arguments):
            seed,start=arguments
            deck=deepcopy(frozen)
            deck['sampling']['seed']=seed
            deck['initial_particles']=deepcopy(start)
            sim=construct_case(deck,base_directory)[0]
            with ownership:
                return stack.enter_context(sim)

        setup=perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as builders:
            sims=list(builders.map(build,zip(seeds,starts,strict=True)))
        report['pilot_setup_s']=perf_counter()-setup
        # Join the workers before releasing any native handle, including on failure.
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        names=[species.name for species in sims[0].species]
        active=[i for i,activity in enumerate(sims[0].activities) if activity>0.]
        observables=[(names[i],targets[i],[i],None) for i in active]
        report['initial_counts']=[sim.counts.tolist() for sim in sims]
        if minimums is not None:
            columns=[i for i,m in enumerate(minimums) if m>0]
            key='joint occupancy'
            if key in names:
                raise ValueError('species name collides with joint occupancy diagnostic')
            observables.append((key,joint_mcse,columns,[minimums[i] for i in columns]))

        def sample(sim):
            return sim.run(block_steps,sample_every=sample_every,record_energy=False)['counts']

        previous=None
        for index in range(steps_limit if active else 0):
            tick=perf_counter()
            counts=np.asarray(list(pool.map(sample,sims)))
            metrics=_observable_metrics(counts,observables)
            steps=(index+1)*block_steps
            stable=_stable(previous,metrics)
            report['blocks'].append({'start_attempts':steps-block_steps,'end_attempts':steps,
                                     'wall_s':perf_counter()-tick,'stable_with_previous':stable,
                                     'observables':metrics})
            if stable:
                frozen['sampling']['burnin']=steps
                report.update(status='selected',reason='consecutive_stable_windows',selected_burnin=steps)
                break
            previous=metrics
    report['pilot_wall_s']=perf_counter()-started
    return frozen,clean_json(report)
