"""Conservative selection of a fixed sampler per reservoir, before submission."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import math
from time import perf_counter

import numpy as np

from .cache import content_key
from .cli import construct_case
from .statistics import chain_mean_interval, integrated_autocorrelation_time
from .topology import Molecule, activity_from_fugacity_pa


# Conservative scheduling heuristics. Neither quantity enters the Hamiltonian.
VERSION = 4
EWALD_VERSION = 7
CUDA_VERSION = 8
_MIN_ACTIVITY = .025   # z sigma^3
_MIN_DENSITY = .20    # <N> sigma^3 / V
_LARGE_VOLUME, _LARGE_COUNT = 1500., 256
_MIN_BULK_COUNT = 32.
_MIN_GAIN = 1.5
_BURN, _STEPS, _EVERY = 20000, 80000, 10
_EWALD_BURN, _EWALD_STEPS = 60000, 180000
_BATCHES = 8
_MIN_WORK, _MIN_BLOCK = 1000000, 20000
_MOVES = dict(insert=.35, delete=.35, translate=.30, rotate=0., regrow=0.)
_ORIGINAL = dict(insert=.25, delete=.25, translate=.20, rotate=.10, regrow=.20)
_DENSE = dict(sampling_mode='dense', dense_kernel='cpp', trials=1, grid_root_bias=.95,
              guest_update='incremental', move_weights=_MOVES)
_DENSE_EWALD = dict(sampling_mode='dense-ewald', dense_kernel='cpp', trials=1, grid_root_bias=.95,
                    guest_update='incremental', max_translation=.5, max_rotation=1.2,
                    move_weights=dict(insert=.42, delete=.42, translate=.12, rotate=.04, regrow=0.))


def _candidate(deck):
    return _DENSE_EWALD if deck.get('potential', {}).get('coulomb') == 'ewald' else _DENSE


def policy_version(deck):
    if _gpu(deck):
        return CUDA_VERSION
    return EWALD_VERSION if _candidate(deck) is _DENSE_EWALD else VERSION


def _gpu(deck):
    s = deck['sampling']
    if s.get('short_range_backend') != 'cuda':
        return False
    if _candidate(deck) is _DENSE_EWALD:
        return s.get('reciprocal_backend') in ('cuda', 'cuda-tensor', 'cuda-resident')
    return s.get('reciprocal_backend', 'cpu') == 'cpu'


def _device():
    """Key timing decisions to the selected card, runtime and both libraries."""
    import ctypes as C
    import os
    from pathlib import Path
    from .fast import FastGCMC
    from .kernels import _load_native

    try:
        lib = _load_native()
        path = Path(lib._name).with_name('libporemc_ewald_cuda' + Path(lib._name).suffix)
        if not hasattr(lib, 'poremc_short_cuda_dense'):
            return None
        cuda = C.CDLL(str(path))
        query = cuda.poremc_dense_device_v1
        query.argtypes = [C.c_int, C.c_void_p, C.c_size_t]
        query.restype = C.c_int
        device = int(os.environ.get('POREMC_CUDA_DEVICE', 0))
        buf = C.create_string_buffer(512)
        if query(device, buf, len(buf)):
            return None
        return dict(name=buf.value.decode(), ordinal=device,
                    plugin=FastGCMC._binary_id(path), native=FastGCMC._binary_id(lib._name))
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None


def _options(deck):
    result = deepcopy(_candidate(deck))
    if _gpu(deck):
        result.update(dense_kernel='cuda', short_range_backend='cuda', short_range_min_batch=1)
        if _candidate(deck) is _DENSE_EWALD:
            result['reciprocal_backend'] = 'cuda-resident'
    for key in ('max_translation', 'max_rotation'):
        if key in result and key in deck['sampling']:
            result[key] = deck['sampling'][key]
    return result


def _pilot_chains(plan):
    if _candidate(plan['config']) is _DENSE_EWALD:
        return min(4, max(2, plan['replicas']))
    return 2


def _pilot_scale(reduced_volume):
    return min(4, math.ceil(reduced_volume / 800.))


def _diameter(guest):
    # Match the molecular mask's length scale, including zero-LJ end sites.
    return float(max(guest.sigma)) * (1.15 if guest.n_atoms > 1 else 1.)


def _eligible_guest(plan):
    deck = plan['config']
    s = deck['sampling']
    p = deck.get('potential', {})
    # An omitted mode keeps the native default in the input pilot. Explicit
    # modes other than the standard delayed sampler always stay pinned.
    if (s.get('driver') != 'cpp' or ('sampling_mode' in s and s['sampling_mode'] != 'delayed')
            or len(deck['species']) != 1 or not deck.get('host')
            or deck.get('surrogate') or deck.get('root_bias') or plan.get('count_windows')
            or s.get('count_bias') or s.get('adapt') or s.get('partial_regrowth')
            or s.get('host_grid_adaptive') is not None or s.get('host_residual_mlp') is not None
            or (not _gpu(deck) and (s.get('short_range_backend', 'cpu') != 'cpu'
                                    or s.get('reciprocal_backend', 'cpu') != 'cpu'))
            or s.get('dense_kernel') is not None
            or s.get('reciprocal_method', 'direct') != 'direct'
            or s.get('rigid_proposal', 'whole') != 'whole'
            or s.get('guest_update', 'auto') not in ('auto', 'incremental')
            or s.get('max_particles', 100000) > 2**32-1
            or p.get('kind', 'classical') != 'classical'
            or p.get('backend', 'native') != 'native' or p.get('coulomb', 'none') not in ('none', 'ewald')
            or p.get('shifted', True) == 'force'):
        return None
    # Don't replace custom proposals or re-enable exchanges disabled by the caller.
    weights = s.get('move_weights')
    ewald = p.get('coulomb') == 'ewald'
    allowed = (None, _ORIGINAL, _MOVES, {k: v for k, v in _MOVES.items() if v})
    if ewald:
        # Keep explicit exchange-only protocols intact. Equal weights are a
        # standard RASPA import for rigid gases, including CuBTC.
        allowed = (None, _ORIGINAL, dict.fromkeys(_ORIGINAL, .5))
    if (s.get('trials', 8) not in (2, 8, 10) or s.get('grid_root_bias', 0.) not in (0., .6)
            or weights not in allowed):
        return None
    definition = dict(deck['species'][0])
    if 'internal_partition' in definition:
        return None
    definition.pop('atomic_numbers', None)
    guest = Molecule.from_dict(definition)
    if ewald:
        if _gpu(deck) and (guest.n_atoms > 16 or s.get('host_grid_cap', 1.e5) <= 0):
            return None
        if (guest.is_rigid and guest.n_atoms > 1 and np.any(guest.charge)
                and abs(sum(guest.charge)) <= 1.e-10 and np.any((guest.sigma > 0) & (guest.epsilon > 0))):
            return guest
        return None
    if (guest.is_rigid and guest.n_atoms == 1 and guest.charge[0] == 0
            and guest.sigma[0] > 0 and guest.epsilon[0] > 0):
        return guest
    return None


def _activity(reservoir, temperature, guest):
    if set(reservoir) == {'activities_A3_inverse'}:
        z, = reservoir['activities_A3_inverse']
        return float(z)
    if set(reservoir) == {'fugacities_Pa'}:
        f, = np.asarray(reservoir['fugacities_Pa'], dtype=float)
    else:
        fraction, = np.atleast_1d(np.asarray(reservoir['mole_fractions'], dtype=float))
        phi, = np.atleast_1d(np.asarray(reservoir.get('fugacity_coefficients', 1.), dtype=float))
        f = float(reservoir['pressure_Pa']) * fraction * phi
    return activity_from_fugacity_pa(f, temperature, guest)


def _batch_tau(counts):
    """Estimate correlation time from disjoint batch means across the probe chains."""
    x = np.asarray(counts, dtype=float)
    size = x.shape[1] // _BATCHES
    if size == 0 or np.ptp(x) == 0:
        return math.nan
    means = x[:, :size * _BATCHES].reshape(-1, size).mean(axis=1)
    return _EVERY * max(1., size * means.var(ddof=1) / x.var(ddof=1))


def _pilot(plan, work, cache, point, dense, *, confirm=False):
    deck = deepcopy(plan['config'])
    deck['reservoir'] = plan['reservoirs'][point]
    sampling = deck['sampling']
    if dense:
        sampling.update(_options(deck))
    if sampling.get('sampling_mode') in ('delayed', 'dense-ewald'):
        sampling['host_field_cache'] = str(cache)
    # Identical reservoirs receive identical probe streams in any sweep order.
    key = int(content_key({'probe': deck['reservoir']}, {})[:16], 16)

    def measure(replica):
        seq = np.random.SeedSequence([20261215, key, replica, 7211, int(dense)],
                                     spawn_key=(1,) if confirm else ())
        seed = int(seq.generate_state(1, dtype=np.uint64)[0])
        trial = dict(deck, sampling=dict(sampling, seed=seed))
        start = perf_counter()
        with construct_case(trial, work)[0] as sim:
            setup = perf_counter() - start
            volume = sim.volume / _diameter(sim.species[0])**3
            # More attempts per chain for larger boxes, with a bounded cost.
            # The faster Dense evaluator can afford a longer correlation trace.
            scale = _pilot_scale(volume)
            steps = _STEPS * scale * (6 if confirm else 3 if dense else 1)
            burn = _BURN * scale
            if _candidate(deck) is _DENSE_EWALD:
                # Slow filling of charged pores can look like fast mixing on
                # a short trace from an empty cell.
                burn = _EWALD_BURN * scale
                steps = _EWALD_STEPS * scale * (4 if confirm else 2 if dense else 1)
            result = sim.run(steps, burnin=burn, sample_every=_EVERY, record_energy=False)
            if dense and _gpu(deck):
                device_run = result.get('short_range', {}).get('dense_run', {})
                if device_run.get('attempts') != steps + burn or not device_run.get('kernel_launches'):
                    raise RuntimeError('CUDA Dense pilot did not execute the requested trajectory')
                tracked = result['acceleration']['cavity']['tracked_energy_K']
                if not math.isclose(sim.total_energy(), tracked, abs_tol=1.e-7, rel_tol=1.e-11):
                    raise RuntimeError('CUDA Dense pilot energy audit failed')
            return seed, setup, result['production_seconds'], np.asarray(result['counts'])[:, 0], volume, burn

    replicas = _pilot_chains(plan)
    with ThreadPoolExecutor(max_workers=min(replicas, plan['replicas'])) as pool:
        runs = list(pool.map(measure, range(replicas)))
    seeds, setup, times, counts, volumes, burnin = zip(*runs, strict=True)
    stats = chain_mean_interval(counts)
    tau = float(np.mean([integrated_autocorrelation_time(x) for x in counts])) * _EVERY
    # Charge every block for initialization. Compare a single chain on the
    # critical path against the full planning time even for parallel replicas.
    steps = stats['draws_per_chain'] * _EVERY
    block = plan['dense_block_steps'] if dense else plan['block_steps']
    blocks = math.ceil(sampling['steps'] / block)
    projected = (blocks * (max(setup) if dense else min(setup))
                 + (sampling['steps'] + sampling['burnin']) * sum(times) / (replicas * steps))
    return dict(**stats, reduced_volume=volumes[0], reduced_density=stats['mean'] / volumes[0],
                seeds=seeds, setup_s=setup, production_s=times, projected_chain_s=projected,
                steps=steps, burnin=burnin[0], tau_steps=tau, batch_tau_steps=_batch_tau(counts))


def _loaded(row):
    return (row['reduced_density'] >= _MIN_DENSITY or
            (row['reduced_volume'] >= _LARGE_VOLUME and row['mean'] >= _LARGE_COUNT))


def _informative(row):
    return (row['ess'] >= 12 and row['rank_split_rhat'] < 1.10 and row['tau_steps'] > 0
            and math.isfinite(row['mcse']) and row['projected_chain_s'] > 0)


def _decide(report):
    before = report['input']
    after = report.get('confirmation', report['dense'])
    for row in (before, after):
        if not _informative(row):
            return 'inconclusive_pilot'
        if not _loaded(row):
            return 'low_loading'
    if abs(before['mean'] - after['mean']) > 4 * math.hypot(before['mcse'], after['mcse']):
        return 'pilot_disagreement'
    cost = max(after['projected_chain_s'], report['dense']['projected_chain_s']) + report['pilot_seconds']
    speed = before['projected_chain_s'] / cost
    report['projected_step_gain'] = speed
    report['projected_ess_gain'] = (speed * after['ess'] / before['ess']
                                    * before['steps'] / after['steps'])
    # Compare decorrelation per attempt separately from between-chain variance.
    report['projected_tau_gain'] = speed * before['tau_steps'] / max(
        report['dense']['tau_steps'], after['tau_steps'])
    if 'confirmation' in report:
        # Use disjoint batch means for a second efficiency estimate on independent
        # probes. Require at least five correlation times per batch and the
        # production R-hat threshold. Keep the chain MCSE for mean agreement.
        if (after['rank_split_rhat'] >= 1.01 or
                any(r['steps'] / _BATCHES < 5 * r['tau_steps'] for r in (before, after))):
            return 'inconclusive_pilot'
        report['projected_batch_gain'] = speed * before['batch_tau_steps'] / after['batch_tau_steps']
        gain = report['projected_batch_gain']
    else:
        gain = report['projected_ess_gain']
    if not all(math.isfinite(x) and x >= _MIN_GAIN for x in (speed, gain, report['projected_tau_gain'])):
        return 'insufficient_gain'
    return 'dense_selected'


def _volume(plan):
    deck = plan['config']
    if plan['framework'] is not None and 'cell_A' not in deck:
        from .io import cell_from_parameters, number, parse_cif

        data, _ = parse_cif(plan['framework'])
        cell = cell_from_parameters(*(number(data['_cell_length_' + k]) for k in 'abc'),
                                    *(number(data.get('_cell_angle_' + k, 90)) for k in ('alpha','beta','gamma')))
        return float(np.linalg.det(cell)) * math.prod(deck['host'].get('replicas', (1,1,1)))
    cell = np.asarray(deck.get('cell_A', [30.]*3), float)
    return float(np.prod(cell) if cell.shape == (3,) else np.linalg.det(cell))


def screen(plan, default_blocks):
    """Return None for ordinary jobs, preserving their entire original plan."""
    deck = plan['config']
    sampling = deck['sampling']
    if (plan['replicas'] * sampling['steps'] < _MIN_WORK or
            (not default_blocks and plan['block_steps'] < _MIN_BLOCK)):
        return None
    guest = _eligible_guest(plan)
    if guest is None:
        return None
    size = _volume(plan) / _diameter(guest)**3
    if _candidate(deck) is _DENSE_EWALD:
        # Skip a comparison when the original probes alone would use up
        # the time budget for a 1.5x improvement at the input attempt rate.
        waves = math.ceil(_pilot_chains(plan) / plan['replicas'])
        cost = (_EWALD_BURN + _EWALD_STEPS) * _pilot_scale(size) * waves
        if sampling['steps'] + sampling['burnin'] <= _MIN_GAIN * cost:
            return None
    initial = len(deck.get('initial_particles', []))
    decisions = []
    for point, reservoir in enumerate(plan['reservoirs']):
        activity = _activity(reservoir, float(deck['temperature_K']), guest)
        reduced = activity * _diameter(guest)**3
        reason = 'low_activity'
        if reduced > 0:
            if reduced >= _MIN_ACTIVITY:
                reason = 'activity'
            elif size >= _LARGE_VOLUME and size * reduced >= _MIN_BULK_COUNT:
                reason = 'large_box'
            elif initial >= _MIN_DENSITY * size or initial >= _LARGE_COUNT:
                reason = 'preload'
        decisions.append(dict(point=point, selected='input', trigger=reason, reason=reason,
                              reduced_activity=reduced, block_steps=plan['block_steps']))
    if all(row['trigger']=='low_activity' for row in decisions):
        return None
    # Preserve the caller's explicit checkpoint cadence. Only automatically
    # sized Dense blocks are made longer to amortize periodic image setup.
    block = plan['block_steps']
    if default_blocks:
        every = sampling['sample_every']
        block = min(sampling['steps'], (200000 // every) * every)
    result = dict(points=decisions, reduced_volume=size, dense_block_steps=block)
    if _gpu(deck):
        # Low activity, pinned inputs and tiny jobs never open a CUDA context.
        device = _device()
        if device is None:
            return None
        result['cuda_device'] = device
    return result


def screen_for_plan(plan, default_blocks):
    """Resolve low pressure before any loading pilots, including short mixture runs."""
    from .low_pressure import defaults, is_low_pressure

    screened = screen(plan, default_blocks)
    deck = plan['config']
    if _gpu(deck) or plan.get('count_windows') or 'mlp_models' in plan:
        return screened
    low = [i for i, r in enumerate(plan['reservoirs']) if is_low_pressure(r)]
    if not low:
        return screened
    options = {} if 'host_grid_tuning' in plan else defaults(deck)
    if screened is None:
        if not options:
            return None
        screened = dict(dense_block_steps=plan['block_steps'], points=[
            dict(point=i, selected='input', trigger='input', reason='input', block_steps=plan['block_steps'])
            for i in range(len(plan['reservoirs']))])
    for i in low:
        row = screened['points'][i]
        if options:
            row.update(selected='delayed', trigger='low_pressure', reason='low_pressure', options=options)
        elif row['trigger'] != 'low_activity':
            row.update(trigger='low_pressure', reason='input')
    return screened


def needs_pilot(row):
    return row['trigger'] not in ('low_activity', 'low_pressure', 'input')


def select_samplers(plan, work, cache, screened):
    """Freeze decisions. No pilot configuration, trace or RNG enters production."""
    plan = dict(plan, dense_block_steps=screened['dense_block_steps'])
    candidate = _candidate(plan['config'])
    decisions = screened['points']
    seen = {}
    for point, row in enumerate(decisions):
        if not needs_pilot(row):
            continue
        identity = content_key({'reservoir': plan['reservoirs'][point]}, {})
        if identity in seen:
            original = seen[identity]
            decisions[point] = dict(decisions[original], point=point, reused_point=original)
            continue
        seen[identity] = point
        start = perf_counter()
        try:
            row['input'] = _pilot(plan, work, cache, point, False)
            if not _loaded(row['input']):
                row['reason'] = 'low_loading'
                continue
            if candidate is _DENSE_EWALD and not _informative(row['input']):
                row['reason'] = 'inconclusive_pilot'
                continue
            row['dense'] = _pilot(plan, work, cache, point, True)
            row['pilot_seconds'] = perf_counter() - start
            row['reason'] = _decide(row)
            # One independent, longer confirmation only for conflicting
            # rate estimates. No retries for poor mixing or a mean mismatch.
            if (row['reason'] == 'insufficient_gain' and row['projected_step_gain'] >= _MIN_GAIN
                    and row['projected_tau_gain'] >= _MIN_GAIN
                    and row['projected_ess_gain'] < _MIN_GAIN):
                row['initial_ess_gain'] = row['projected_ess_gain']
                row['confirmation'] = _pilot(plan, work, cache, point, True, confirm=True)
                row['pilot_seconds'] = perf_counter() - start
                row['reason'] = _decide(row)
        except (OSError, RuntimeError, ValueError, MemoryError) as exc:
            # Workers may have a native backend that the planning host lacks.
            row.update(reason='dense_unavailable' if 'input' in row else 'pilot_unavailable',
                       error=str(exc))
            continue
        finally:
            row['pilot_seconds'] = perf_counter() - start
        if row['reason'] == 'dense_selected':
            row.update(selected=candidate['sampling_mode'], block_steps=plan['dense_block_steps'])
    return dict(policy='auto', version=policy_version(plan['config']), **screened, dense_options=_options(plan['config']),
                sample_every=_EVERY, pilot_replicas=_pilot_chains(plan), min_work=_MIN_WORK, min_block=_MIN_BLOCK,
                large_volume=_LARGE_VOLUME, large_count=_LARGE_COUNT, min_bulk_count=_MIN_BULK_COUNT,
                min_reduced_activity=_MIN_ACTIVITY, min_reduced_density=_MIN_DENSITY, min_gain=_MIN_GAIN)
