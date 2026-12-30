"""Durable molecular simulation plans, independent chains and sample blocks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import copy
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import uuid

import numpy as np

from .cache import content_key
from .cli import clean_json, construct_case
from .dft_reference import plan_dft_references
from .mlp_schedule import freeze_models, plan_mlp_models
from .statistics import chain_mean_interval
from .units import uptake_mmol_g


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _publish(path, data):
    """Make a complete artifact visible before exposing it in the job ledger."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(_encode(clean_json(data)))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        if os.name == 'posix':
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _input_snapshot(config, base_directory, host_residual_mlp=None):
    config = copy.deepcopy(config)
    base = Path(base_directory).resolve()

    def input_file(relative):
        path = (base / relative).resolve()
        if not path.is_relative_to(base):
            raise ValueError('planned model files must be inside the input directory')
        return path

    config['species'] = [_read(input_file(m['file'])) if set(m) == {'file'} else m
                         for m in config['species']]
    host = config.get('host', {})
    cif = None
    if 'cif' in host:
        cif = input_file(host['cif']).read_text(encoding='utf-8')
        host['cif'] = 'framework.cif'
        if isinstance(host.get('force_field'), str):
            host['force_field'] = _read(input_file(host['force_field']))
    sampling = config.setdefault('sampling', {})
    if sampling.get('cuda_library'):
        raise ValueError('scheduled runs use the installed reciprocal backend')
    model = sampling.get('host_residual_mlp') if host_residual_mlp is None else host_residual_mlp
    if model is None or model is False:
        sampling.pop('host_residual_mlp', None)
    else:
        if not isinstance(model, dict):
            raise ValueError('host_residual_mlp requires a model object, a file reference, or false')
        if (sampling.get('driver') != 'cpp' or sampling.get('sampling_mode') != 'delayed'
                or sampling.get('reciprocal_method', 'direct') != 'direct'
                or sampling.get('reciprocal_backend', 'cpu') != 'cpu'
                or sampling.get('short_range_backend', 'cpu') != 'cpu'
                or config.get('potential', {}).get('kind', 'classical') != 'classical'
                or config.get('surrogate')):
            raise ValueError('host_residual_mlp requires CPU direct electrostatics and C++ delayed sampling with a classical target')
        if 'file' in model:
            if set(model) != {'file'} or not isinstance(model['file'], str) or not model['file']:
                raise ValueError('host_residual_mlp file requires only a path string')
            model = _read(input_file(model['file']))
        from .host_mlp import normalize_host_mlp
        from .topology import Molecule

        species = []
        for definition in config['species']:
            definition = dict(definition)
            definition.pop('internal_partition', None)
            definition.pop('atomic_numbers', None)
            species.append(Molecule.from_dict(definition))
        sampling['host_residual_mlp'] = normalize_host_mlp(model, species)
    for key in ('host_grid_cache', 'host_field_cache'):
        sampling.pop(key, None)
    if sampling.get('host_grid_adaptive') is not None:
        from .fast import _normalize_host_grid_adaptive

        sampling['host_grid_adaptive'] = _normalize_host_grid_adaptive(sampling['host_grid_adaptive'])
    if config.get('root_bias'):
        config['root_bias'].pop('cache_dir', None)
    return config, cif


def _integer(value, name, minimum=1, maximum=2**63-1):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be an integer in [{minimum}, {maximum}]')
    return value


def make_plan(config, *, base_directory='.', pressure_pa=None, reservoirs=None,
              count_windows=None,replicas=4, block_steps=10000, count_mcse=None,
              log_selectivity_mcse=None, host_residual_mlp=None, dft_reference=None, mlp=None):
    """Freeze molecular input and a fixed production budget for each reservoir."""
    config, cif = _input_snapshot(config, base_directory, host_residual_mlp)
    sampling = config['sampling']
    if count_windows is not None:
        if pressure_pa is not None or reservoirs is not None or 'count_bias' in sampling:
            raise ValueError('count windows use one reservoir and supply their own biases')
        if sampling.get('driver','python')!='python':
            raise ValueError('count windows require the Python GCMC driver')
        from .free_energy import HarmonicCountBias
        if not isinstance(count_windows,list) or len(count_windows)<2:
            raise ValueError('provide at least two count windows')
        biases=[HarmonicCountBias(**x) for x in count_windows]
        coefficient=np.asarray(biases[0].coefficients)
        if (coefficient.shape!=(len(config['species']),) or not coefficient.any()
                or any(not np.array_equal(b.coefficients,coefficient) for b in biases)):
            raise ValueError('all windows must share one nonzero count coordinate')
        reservoirs=[config['reservoir'] for _ in biases]
    if pressure_pa is not None and reservoirs is not None:
        raise ValueError('give pressure_pa or reservoirs')
    if pressure_pa is not None:
        reservoir = config['reservoir']
        if 'mole_fractions' not in reservoir:
            raise ValueError('pressure points require fixed reservoir mole fractions')
        reservoirs = [{**reservoir, 'pressure_Pa': p} for p in pressure_pa]
    reservoirs = [config['reservoir']] if reservoirs is None else copy.deepcopy(reservoirs)
    if not reservoirs or not all(isinstance(r, dict) for r in reservoirs):
        raise ValueError('provide at least one reservoir')
    replicas = _integer(replicas, 'replicas')
    steps = _integer(sampling.get('steps', 10000), 'steps')
    burnin = _integer(sampling.get('burnin', 1000), 'burnin', 0)
    every = _integer(sampling.get('sample_every', 10), 'sample_every')
    block_steps = min(steps, _integer(block_steps, 'block_steps'))
    if steps % every or block_steps % every:
        raise ValueError('steps and block_steps must be multiples of sample_every')
    for goal in (count_mcse, log_selectivity_mcse):
        if goal is not None and (not math.isfinite(goal) or goal <= 0):
            raise ValueError('precision targets must be positive and finite')
    if log_selectivity_mcse is not None and (
        len(config['species']) != 2
        or any(len(r.get('mole_fractions', []))!=2 or min(r['mole_fractions'])<=0 for r in reservoirs)
    ):
        raise ValueError('a selectivity target requires two positive bulk mole fractions')
    sampling.update(steps=steps, burnin=burnin, sample_every=every)
    metadata = config.get('metadata')
    if dft_reference is None and isinstance(metadata, dict):
        dft_reference = metadata.get('dft_reference')
    plan = {'config': config, 'framework': cif, 'reservoirs': reservoirs, 'replicas': replicas,
            'block_steps': block_steps, 'count_mcse': count_mcse,
            'log_selectivity_mcse': log_selectivity_mcse,'count_windows':count_windows}
    if dft_reference is not None:
        plan['dft_references'] = plan_dft_references(dft_reference, config['species'], reservoirs)
        if isinstance(metadata, dict) and 'dft_reference' in metadata:
            metadata['dft_reference'] = copy.deepcopy(dft_reference)
    deck_mlp = metadata.pop('mlp', None) if isinstance(metadata, dict) else None
    if isinstance(metadata, dict) and not metadata and deck_mlp is not None:
        config.pop('metadata')
    policy = deck_mlp if mlp is None else mlp
    if policy is not None and policy is not False:
        models = plan_mlp_models(policy, config['species'], reservoirs, config.get('initial_particles', ()))
        if any(choice['model'] is not None for choice in models):
            if sampling.get('driver','python') != 'python':
                raise ValueError('an atomistic MLP target requires the Python sampling driver')
            from .atomistic_mlp import rigid_guest_numbers
            from .topology import Molecule

            for definition in config['species']:
                definition = dict(definition)
                numbers = definition.pop('atomic_numbers', None)
                if definition.pop('internal_partition', None) is not None:
                    raise ValueError('an atomistic MLP target requires rigid all-atom guests')
                rigid_guest_numbers(Molecule.from_dict(definition), numbers)
        plan['mlp_models'] = models
    return plan


def _isotherm_tuning_point(plan):
    """Return the middle distinct positive pressure of an eligible isotherm."""
    config = plan['config']
    sampling = config['sampling']
    reservoirs = plan['reservoirs']
    if (len(reservoirs) < 5 or plan['count_windows'] is not None
            or not config.get('host') or config.get('surrogate')
            or config.get('potential', {}).get('kind', 'classical') != 'classical'
            or sampling.get('driver') != 'cpp' or sampling.get('sampling_mode') != 'delayed'
            or sampling.get('reciprocal_method', 'direct') != 'direct'
            or sampling.get('reciprocal_backend', 'cpu') != 'cpu'
            or sampling.get('short_range_backend', 'cpu') != 'cpu'
            or sampling.get('host_grid_adaptive') is not None
            or sampling.get('host_residual_mlp') is not None):
        return None
    composition = reservoirs[0].get('mole_fractions')
    if composition is None or any(r.get('mole_fractions') != composition for r in reservoirs):
        return None

    by_pressure = {}
    for index, reservoir in enumerate(reservoirs):
        pressure = reservoir.get('pressure_Pa')
        if (isinstance(pressure, bool) or not isinstance(pressure, (int, float))
                or not math.isfinite(pressure) or pressure < 0
                or 'fugacities_Pa' in reservoir or 'activities_A3_inverse' in reservoir):
            return None
        if pressure > 0:
            by_pressure.setdefault(pressure, index)
    if len(by_pressure) < 5:
        return None
    middle = sorted(by_pressure)[len(by_pressure) // 2]
    return by_pressure[middle]


def _point_block_steps(plan, point):
    policy = plan.get('sampling_policy')
    if policy:
        return policy['points'][point].get('block_steps', plan['block_steps'])
    return plan['block_steps']


_CUDA_REPLICAS = 96


def _device_plan(plan, point=None):
    """Look up the frozen device loop at a point, or require all points."""
    sampling = plan['config']['sampling']
    policy = plan.get('sampling_policy')
    if policy:
        choices = policy['points'] if point is None else [policy['points'][point]]
        if any(row['selected'] not in ('dense', 'dense-ewald') for row in choices):
            return False
        sampling = {**sampling, **policy['dense_options']}
    species = plan['config']['species']
    mode = sampling.get('sampling_mode')
    requested = sampling.get('dense_kernel')
    cuda = requested == 'cuda' or (
        requested is None and sampling.get('short_range_backend') == 'cuda'
        and (mode == 'dense' or sampling.get('reciprocal_backend') in ('cuda','cuda-tensor','cuda-resident')))
    return (mode in ('dense', 'dense-ewald') and cuda and sampling.get('trials', 1) == 1
            and len(species) == 1 and len(species[0].get('sigma', ())) <= 16
            and (sampling['sampling_mode']=='dense' or sampling.get('host_grid_cap',1.e5)>0))


def _cuda_width(plan):
    """Size the dominant per-chain buffers before creating simultaneous contexts."""
    deck = plan['config']
    sample = {**deck['sampling'], **plan.get('sampling_policy', {}).get('dense_options', {})}
    sites = len(deck['species'][0]['sigma'])
    capacity = int(sample.get('max_particles', 100000))
    # Cartesian and fractional coordinates, per-molecule energies, pair
    # matrices, cavity and sample buffers. The policy budgets 2.5 GiB for
    # these arrays, leaving the memory used by the driver and host CSR apart.
    estimate = (48*sites + 16)*capacity + (4 << 20)
    estimate += (16 if sample.get('record_energy',True) else 8)*(sample['steps']//sample['sample_every'])
    if sample['sampling_mode']=='dense-ewald':
        mesh = np.broadcast_to(sample.get('host_grid_mesh',32),(3,))
        kmax = np.broadcast_to(deck.get('potential',{}).get('kmax',6),(3,))
        estimate += sites*17*math.prod(int(m)+3 for m in mesh)
        estimate += 80*math.prod(2*int(k)+1 for k in kmax)
    return max(1,min(plan['replicas'], _CUDA_REPLICAS, (2560 << 20)//estimate))


def _local_workers(plan):
    return _cuda_width(plan) if _device_plan(plan) else 1


class RunStore:
    """Coordinates attempts and publishes one result for each logical block."""

    def __init__(self, root, *, mlp_registry=None):
        self.root = Path(root).resolve()
        self.mlp_registry = mlp_registry
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / 'runs.sqlite3'
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS runs(
                    id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL,
                    plan_id TEXT NOT NULL REFERENCES plans(id), seed TEXT NOT NULL,
                    created REAL NOT NULL, cancelled INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS chains(
                    run TEXT NOT NULL REFERENCES runs(id), point INTEGER NOT NULL,
                    replica INTEGER NOT NULL, seed TEXT NOT NULL, next_block INTEGER NOT NULL DEFAULT 0,
                    generation INTEGER NOT NULL DEFAULT 0, lease REAL NOT NULL DEFAULT 0, owner TEXT,
                    status TEXT NOT NULL DEFAULT 'queued', error TEXT,
                    PRIMARY KEY (run,point,replica)
                );
                CREATE TABLE IF NOT EXISTS blocks(
                    run TEXT NOT NULL, point INTEGER NOT NULL, replica INTEGER NOT NULL,
                    block INTEGER NOT NULL, path TEXT NOT NULL, last_step INTEGER NOT NULL,
                    committed REAL NOT NULL,
                    PRIMARY KEY (run,point,replica,block),
                    FOREIGN KEY (run,point,replica) REFERENCES chains(run,point,replica)
                );
            """)

    @contextmanager
    def _db(self, write=False):
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                if write:
                    db.execute('BEGIN IMMEDIATE')
                yield db
        finally:
            db.close()

    def _freeze_isotherm_grid(self, plan, pilot_point):
        import fcntl

        from .grid_tuning import tune_host_grid

        # One resolution per untuned request. Pilot timings never enter the plan hash.
        request = content_key({'isotherm_grid_tuning': 1, 'plan': plan}, {})
        directory = self.root / 'grid-tuning'
        directory.mkdir(exist_ok=True)
        report_path = directory / (request + '.json')
        with (directory / (request + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if report_path.is_file():
                report = _read(report_path)
            else:
                pilot = copy.deepcopy(plan['config'])
                pilot['reservoir'] = plan['reservoirs'][pilot_point]
                with tempfile.TemporaryDirectory(dir=directory) as work:
                    if plan['framework'] is not None:
                        (Path(work) / 'framework.cif').write_text(plan['framework'], encoding='utf-8')
                    _, report = tune_host_grid(pilot, work, count_mcse=plan['count_mcse'] or .2)
                _publish(report_path, report)

        sampling = plan['config']['sampling']
        if report['status'] == 'selected':
            grid = report['selected']
            sampling['host_grid_mesh'] = grid['mesh']
            if 'adaptive' in grid:
                sampling['host_grid_adaptive'] = grid['adaptive']
        else:
            mesh = sampling.get('host_grid_mesh', 32)
            grid = {'mesh': [mesh] * 3 if isinstance(mesh, int) else mesh}
        plan['host_grid_tuning'] = {
            'status': report['status'], 'selected': grid, 'pilot_point': pilot_point,
            'pilot_pressure_pa': plan['reservoirs'][pilot_point]['pressure_Pa'],
            'report': report_path.relative_to(self.root).as_posix(),
        }

    def _freeze_samplers(self, plan, default_blocks):
        from .sampling_policy import needs_pilot, policy_version, screen_for_plan, select_samplers

        screened = screen_for_plan(plan, default_blocks)
        if screened is None:
            return
        # A repeated plan must replay its first decision, including fallbacks.
        version = policy_version(plan['config'])
        if not any(needs_pilot(row) for row in screened['points']):
            plan['sampling_policy'] = dict(policy='auto', version=version, points=screened['points'])
            return
        import fcntl
        key = {'sampling_policy': version, 'plan': plan,
               'dense_block_steps': screened['dense_block_steps']}
        if any(row['trigger'] == 'low_pressure' for row in screened['points']):
            key['screened_points'] = screened['points']
        if 'cuda_device' in screened:
            key['cuda_device'] = screened['cuda_device']
        request = content_key(key, {})
        directory = self.root / 'sampling-policy'
        directory.mkdir(exist_ok=True)
        path = directory / (request + '.json')
        with (directory / (request + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                report = _read(path)
            else:
                with tempfile.TemporaryDirectory(dir=directory) as work:
                    if plan['framework'] is not None:
                        (Path(work) / 'framework.cif').write_text(plan['framework'], encoding='utf-8')
                    report = select_samplers(plan, work, self.root / 'cache' / 'fields', screened)
                _publish(path, report)
        # Store the exact overrides in the ticket. Workers never consult a
        # mutable timing report or re-run a pilot on restart.
        plan['sampling_policy'] = {
            'policy': 'auto', 'version': report['version'],
            'report': path.relative_to(self.root).as_posix(),
            'dense_options': report['dense_options'],
            'points': [{k: row[k] for k in ('point', 'selected', 'trigger', 'reason', 'block_steps', 'options') if k in row}
                       for row in report['points']],
        }
        if 'cuda_device' in report:
            plan['sampling_policy']['cuda_device'] = report['cuda_device']

    def plan(self, config, *, host_grid_policy='input', sampling_policy='auto', block_steps=None, **options):
        if host_grid_policy not in ('auto', 'input'):
            raise ValueError('host_grid_policy must be auto or input')
        if sampling_policy not in ('input', 'auto'):
            raise ValueError('sampling_policy must be input or auto')
        plan = make_plan(config, block_steps=10000 if block_steps is None else block_steps, **options)
        if 'mlp_models' in plan:
            models = freeze_models(plan['mlp_models'], self.mlp_registry, self.root/'cache'/'mlp')
            for choice in plan['mlp_models']:
                if choice['model'] is not None:
                    choice.update(models[choice['model']])
        pilot_point = _isotherm_tuning_point(plan) if host_grid_policy == 'auto' else None
        if pilot_point is not None:
            self._freeze_isotherm_grid(plan, pilot_point)
        if sampling_policy == 'auto':
            self._freeze_samplers(plan, block_steps is None)
        plan_id = content_key({'plan': plan}, {})
        with self._db(True) as db:
            db.execute('INSERT OR IGNORE INTO plans VALUES (?,?)', (plan_id, _encode(plan)))
        sample = plan['config']['sampling']
        chains = len(plan['reservoirs'])*plan['replicas']
        answer = {'plan_id': plan_id, 'points': len(plan['reservoirs']), 'chains': chains,
                  'attempts': chains*(sample['burnin']+sample['steps']), 'block_steps': plan['block_steps'],
                  'host_residual_mlp_enabled': 'host_residual_mlp' in sample}
        for key in ('host_grid_tuning', 'dft_references', 'mlp_models', 'sampling_policy'):
            if key in plan:
                answer[key] = plan[key]
        return answer

    def submit(self, plan_id, seed, idempotency_key):
        seed = _integer(seed, 'seed', 0, 2**64-1)
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ValueError('a nonempty idempotency key is required')
        with self._db(True) as db:
            existing = db.execute('SELECT * FROM runs WHERE idempotency_key=?', (idempotency_key,)).fetchone()
            if existing:
                if (existing['plan_id'], existing['seed'])!=(plan_id, str(seed)):
                    raise ValueError('idempotency key already identifies a different calculation')
                return {'run_id': existing['id'], 'created': False}
            row = db.execute('SELECT body FROM plans WHERE id=?', (plan_id,)).fetchone()
            if row is None:
                raise ValueError('unknown plan')
            plan = json.loads(row['body'])
            run = uuid.uuid4().hex
            db.execute('INSERT INTO runs(id,idempotency_key,plan_id,seed,created) VALUES (?,?,?,?,?)',
                       (run,idempotency_key,plan_id,str(seed),time.time()))
            rows = []
            for point in range(len(plan['reservoirs'])):
                for replica in range(plan['replicas']):
                    chain_seed = np.random.SeedSequence([seed,point,replica]).generate_state(1,dtype=np.uint64)[0]
                    rows.append((run,point,replica,str(int(chain_seed))))
            db.executemany('INSERT INTO chains(run,point,replica,seed) VALUES (?,?,?,?)', rows)
        return {'run_id': run, 'created': True}

    @staticmethod
    def _run(db, run):
        row = db.execute('SELECT runs.*,plans.body FROM runs JOIN plans ON plan_id=plans.id WHERE runs.id=?',
                         (run,)).fetchone()
        if row is None:
            raise ValueError('unknown run')
        return row

    def claim(self, run, *, owner='local', lease_seconds=120, point=None):
        now = time.time()
        with self._db(True) as db:
            meta = self._run(db,run)
            if meta['cancelled']:
                return None
            chain = db.execute("""
                SELECT * FROM chains WHERE run=? AND (? IS NULL OR point=?) AND (status='queued' OR
                    (status='running' AND owner='local' AND lease<=?))
                ORDER BY CASE WHEN ? IS NULL THEN next_block ELSE replica END,point,replica LIMIT 1
            """, (run, point, point, now, point)).fetchone()
            if chain is None:
                return None
            key = (run,chain['point'],chain['replica'])
            idx = chain['next_block']
            previous = db.execute('SELECT path FROM blocks WHERE run=? AND point=? AND replica=? AND block=?',
                                  (*key,idx-1)).fetchone() if idx else None
            if idx and previous is None:
                raise RuntimeError('missing committed predecessor block')
            token = chain['generation']+1
            db.execute("UPDATE chains SET status='running',generation=?,lease=?,owner=? WHERE run=? AND point=? AND replica=?",
                       (token,now+lease_seconds,owner,*key))
        attempt = self.root/'runs'/run/f"p{key[1]:04d}-r{key[2]:04d}"/f'b{idx:06d}-a{token:06d}'
        return {'run': run, 'point': key[1], 'replica': key[2], 'generation': token, 'block': idx,
                'seed': int(chain['seed']), 'plan': json.loads(meta['body']),
                'previous': previous['path'] if previous else None, 'attempt': str(attempt),
                'cache': str(self.root/'cache'/'fields')}

    @staticmethod
    def _ticket_key(ticket):
        return (ticket['run'],ticket['point'],ticket['replica'],ticket['generation'],ticket['block'])

    def extend(self,ticket,seconds):
        with self._db(True) as db:
            db.execute("""UPDATE chains SET lease=? WHERE run=? AND point=? AND replica=?
                          AND generation=? AND next_block=? AND status='running'""",
                       (time.time()+seconds,*self._ticket_key(ticket)))

    def finish(self,ticket,error=None):
        """Publish a block only while its lease generation owns the logical chain."""
        path = Path(ticket['attempt'])/'samples.json'
        block = ticket['block']
        plan = ticket['plan']
        sampling = plan['config']['sampling']
        length = _point_block_steps(plan, ticket['point'])
        start = min(block*length,sampling['steps'])
        end = min(start+length,sampling['steps'])
        last_step = sampling['burnin']+end
        if error is None:
            payload = _read(path)
            expected = list(range(sampling['burnin']+start+sampling['sample_every'],
                                  last_step+1,sampling['sample_every']))
            if payload['sample_steps']!=expected or payload['steps']!=end-start:
                raise ValueError('work block has incorrect global sample steps')
            if _read(Path(ticket['attempt'])/'checkpoint.json')['step_count']!=last_step:
                raise ValueError('work block checkpoint does not match sample steps')
        with self._db(True) as db:
            if self._run(db,ticket['run'])['cancelled']:
                return False
            key = self._ticket_key(ticket)
            row = db.execute("""SELECT status FROM chains WHERE run=? AND point=? AND replica=?
                                AND generation=? AND next_block=?""", key).fetchone()
            if row is None or row['status']!='running':
                return False
            if error is None:
                db.execute('INSERT INTO blocks VALUES (?,?,?,?,?,?,?)',
                           (*key[:3],block,str(path),last_step,time.time()))
                status = 'completed' if end==sampling['steps'] else 'queued'
                next_block = block+1
            else:
                status,next_block = 'failed',block
            db.execute("""UPDATE chains SET status=?,next_block=?,owner=NULL,lease=0,error=?
                          WHERE run=? AND point=? AND replica=?""", (status,next_block,error,*key[:3]))
        return True

    def cancel(self, run):
        with self._db(True) as db:
            self._run(db,run)
            db.execute('UPDATE runs SET cancelled=1 WHERE id=?', (run,))
        return self.status(run)

    def resume(self, run):
        with self._db(True) as db:
            row = self._run(db,run)
            db.execute('UPDATE runs SET cancelled=0 WHERE id=?', (run,))
            states = ('failed','running') if row['cancelled'] else ('failed',)
            for state in states:
                db.execute("""UPDATE chains SET status='queued',generation=generation+1,lease=0,
                              owner=NULL,error=NULL WHERE run=? AND status=?""", (run,state))
        return self.status(run)

    def status(self, run):
        with self._db() as db:
            meta = self._run(db,run)
            totals = dict(db.execute('SELECT status,count(*) FROM chains WHERE run=? GROUP BY status',(run,)))
            progress = db.execute('SELECT count(*),max(last_step) FROM blocks WHERE run=?',(run,)).fetchone()
            failures = [dict(r) for r in db.execute(
                'SELECT point,replica,error FROM chains WHERE run=? AND error IS NOT NULL',(run,))]
        if meta['cancelled']:
            state = 'cancelled'
        else:
            state = next((s for s in ('running','queued','failed','completed') if totals.get(s)), 'queued')
        plan = json.loads(meta['body'])
        sampling = plan['config']['sampling']
        answer = {'run_id':run,'status':state,'chains':totals,'blocks':progress[0],
                  'latest_checkpoint_step':progress[1],'errors':failures,
                  'host_residual_mlp_enabled': 'host_residual_mlp' in sampling}
        for key in ('host_grid_tuning', 'dft_references', 'mlp_models', 'sampling_policy'):
            if key in plan:
                answer[key] = plan[key]
        return answer

    def run_local(self,run,workers=None):
        import fcntl

        with self._db() as db:
            plan = json.loads(self._run(db,run)['body'])
        device_points = {i for i in range(len(plan['reservoirs'])) if _device_plan(plan,i)}
        batch_size = _cuda_width(plan) if workers is None and device_points else workers
        if workers is None:
            workers = _local_workers(plan)
        _integer(workers,'workers')
        self.status(run)

        def loop(resident=None):
            active_point = None
            while True:
                ticket=self.claim(run,point=active_point) if resident else None
                if ticket is None:
                    ticket=self.claim(run)
                if ticket is None:
                    with self._db() as db:
                        live=db.execute("""SELECT 1 FROM chains WHERE run=? AND owner='local'
                                          AND status='running' LIMIT 1""",(run,)).fetchone()
                    if live and self.status(run)['status']!='cancelled':
                        time.sleep(.2)
                        continue
                    return
                tickets = [ticket]
                active_point = ticket['point']
                device = active_point in device_points
                if resident is not None:
                    limit = batch_size if device else workers
                    while len(tickets)<limit:
                        other=self.claim(run,point=active_point)
                        if other is None:
                            break
                        tickets.append(other)
                stop = threading.Event()

                def heartbeat():
                    while not stop.wait(30):
                        for active in tickets:
                            self.extend(active,120)

                thread = threading.Thread(target=heartbeat,daemon=True)
                thread.start()
                try:
                    if device:
                        self._device_blocks(tickets, resident)
                    elif len(tickets)>1:
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            list(pool.map(self._single_block,tickets))
                    else:
                        self._single_block(ticket)
                finally:
                    stop.set()
                    thread.join()

        directory=self.root/'runs'/run
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/'local-controller.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return self.status(run)
            if device_points:
                resident = {}
                try:
                    loop(resident)
                finally:
                    for job in resident.values():
                        job.close()
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(lambda _: loop(),range(workers)))
        return self.status(run)

    def _single_block(self,ticket):
        try:
            run_block(ticket)
            self.finish(ticket)
        except Exception as exc:
            self.finish(ticket, error=f'{type(exc).__name__}: {exc}')

    def _device_blocks(self, tickets, resident):
        """Share launches across replicas, preserving a generation per checkpoint."""
        from .fast import FastGCMC

        # A predecessor path uniquely identifies a committed generation.
        # Keep at most one group alive, including during cancellation/retry.
        required = {t['previous'] for t in tickets}
        for path in list(resident):
            if path not in required:
                resident.pop(path).close()
        groups = {}
        for t in tickets:
            old = resident.pop(t['previous'], None)
            try:
                job = _prepare_block(t, old)
                groups.setdefault(_encode(job.options), []).append((t,job))
            except Exception as exc:
                if old is not None:
                    old.close()
                self.finish(t,error=f'{type(exc).__name__}: {exc}')
        for group in groups.values():
            try:
                rows = FastGCMC.run_replicas([job.sim for _,job in group], **group[0][1].options)
            except Exception as exc:
                # On failure release the entire batch and isolate a faulty
                # replica by starting each ticket at its disk checkpoint.
                for _,job in group:
                    job.close()
                for t,_ in group:
                    if len(group)>1:
                        self._single_block(t)
                    else:
                        self.finish(t,error=f'{type(exc).__name__}: {exc}')
                continue
            for (t,job),row in zip(group,rows,strict=True):
                keep = False
                try:
                    _save_block(t,job,row)
                    committed = self.finish(t)
                    end = (t['block']+1)*_point_block_steps(t['plan'],t['point'])
                    if committed and end < t['plan']['config']['sampling']['steps']:
                        job.sim.count_trace.clear()
                        job.sim.energy_trace.clear()
                        job.sim.sample_steps.clear()
                        resident[str(Path(t['attempt'])/'samples.json')] = job
                        keep = True
                except Exception as exc:
                    self.finish(t,error=f'{type(exc).__name__}: {exc}')
                finally:
                    if not keep:
                        job.close()

    def result(self,run):
        status = self.status(run)
        if status['status']!='completed':
            return status
        with self._db() as db:
            meta = self._run(db,run)
            plan = json.loads(meta['body'])
            rows = list(db.execute('SELECT * FROM blocks WHERE run=? ORDER BY point,replica,block',(run,)))
        grouped = [[[] for _ in range(plan['replicas'])] for _ in plan['reservoirs']]
        for row in rows:
            grouped[row['point']][row['replica']].append(_read(row['path']))
        points = [_point_summary(reservoir,chains,plan) for reservoir,chains in zip(plan['reservoirs'],grouped)]
        if 'sampling_policy' in plan:
            for point, decision in zip(points, plan['sampling_policy']['points'], strict=True):
                point['sampling_decision'] = decision
        summary={**status,'points':points,
                 'elapsed_since_submission_s':max(row['committed'] for row in rows)-meta['created'],
                 'artifacts':[row['path'] for row in rows]}
        if plan.get('count_windows'):
            for point,bias in zip(points,plan['count_windows']):
                point['count_bias']=bias
            summary['free_energy_kT']=_window_summary(plan['count_windows'],grouped)
        return clean_json(summary)


@dataclass
class _Block:
    sim: object
    options: dict
    host: object
    identity: str
    setup: float
    model: dict | None

    def close(self):
        if hasattr(self.sim,'close'):
            self.sim.close()


def _prepare_block(ticket, previous=None):
    plan = ticket['plan']
    config = copy.deepcopy(plan['config'])
    config['reservoir'] = plan['reservoirs'][ticket['point']]
    sampling = config['sampling']
    policy = plan.get('sampling_policy')
    if policy:
        decision = policy['points'][ticket['point']]
        if decision['selected'] in ('dense', 'dense-ewald'):
            sampling.update(policy['dense_options'])
        elif decision['selected'] == 'delayed':
            sampling.update(decision['options'])
    sampling['seed'] = ticket['seed']
    if plan.get('count_windows'):
        sampling['count_bias']=plan['count_windows'][ticket['point']]
    if (sampling.get('driver')=='cpp' and sampling.get('sampling_mode') in ('delayed', 'dense-ewald')
            and sampling.get('host_grid_adaptive') is None):
        sampling['host_field_cache'] = ticket['cache']
    directory = Path(ticket['attempt'])
    directory.mkdir(parents=True,exist_ok=True)
    if plan['framework'] is not None:
        (directory/'framework.cif').write_text(plan['framework'],encoding='utf-8')
    predecessor = ticket['previous']
    checkpoint = (_read(Path(predecessor).with_name('checkpoint.json'))
                  if predecessor and previous is None else None)
    start = time.perf_counter()
    choice = plan['mlp_models'][ticket['point']] if 'mlp_models' in plan else None
    target = ({k:v for k,v in choice.items() if k not in ('point','species','selected_by')}
              if choice and choice['model'] is not None else None)
    if previous is not None:
        sim,options,host,identity = previous.sim,dict(previous.options),previous.host,previous.identity
    elif target is None:
        sim,options,host,identity,_ = construct_case(config,directory,checkpoint=checkpoint,auto_sampling=False)
    else:
        sim,options,host,identity,_ = construct_case(
            config,directory,checkpoint=checkpoint,mlp_target=target,
            mlp_directory=Path(ticket['cache']).parent/'mlp')
    setup = time.perf_counter()-start
    block = ticket['block']
    length = _point_block_steps(plan, ticket['point'])
    options['steps'] = min(length,sampling['steps']-block*length)
    if block:
        options.update(burnin=0,adapt=False)
    return _Block(sim,options,host,identity,setup,choice if target is not None else None)


def _save_block(ticket,job,result):
    directory = Path(ticket['attempt'])
    policy = ticket['plan'].get('sampling_policy')
    sim = job.sim
    snapshot = sim.checkpoint()
    snapshot.update(count_trace=[],energy_trace=[],sample_steps=[],physics_id=job.identity)
    result.update(setup_seconds=job.setup,species_order=[m.name for m in sim.species],
                  framework_mass_amu=job.host.mass_amu)
    if policy:
        result['sampling_decision'] = policy['points'][ticket['point']]
    if hasattr(sim,'profile'):
        result['kernel_profile']=sim.profile
    if job.model is not None:
        result['mlp_model'] = job.model
        result['mlp_profile'] = sim.target_potential.profile
    _publish(directory/'checkpoint.json',snapshot)
    _publish(directory/'samples.json',result)


def run_block(ticket):
    """Compute one fixed-length block. Works on a worker without the run database."""
    job = _prepare_block(ticket)
    try:
        _save_block(ticket,job,job.sim.run(**job.options))
    finally:
        job.close()


def _point_summary(reservoir,chains,plan):
    first = chains[0][0]
    x = np.asarray([[row for b in chain for row in b['counts']] for chain in chains], dtype=float)
    names = first['species_order']
    metrics = {name:chain_mean_interval(x[:,:,i]) for i,name in enumerate(names)}
    for i,name in enumerate(names):
        metrics[name]['nonzero_draws'] = int(np.count_nonzero(x[:,:,i]))
    mass = first['framework_mass_amu']
    uptake = None if not mass else {name:uptake_mmol_g(m['mean'],mass) for name,m in metrics.items()}
    uptake_intervals = None if not mass else {
        name:[uptake_mmol_g(bound,mass) for bound in value['ci95']] for name,value in metrics.items()}
    selectivity = None
    fractions = reservoir.get('mole_fractions',[])
    if len(names)==len(fractions)==2 and min(fractions)>0:
        a,b=x.mean(axis=(0,1))
        if a>0 and b>0:
            log_s=math.log(a/b)-math.log(fractions[0]/fractions[1])
            # Delta method keeps the two counts from each draw together.
            result=chain_mean_interval(x[:,:,0]/a-x[:,:,1]/b+log_s)
            selectivity={'direction':names,'estimate':math.exp(log_s),'log':result}
            if all(math.isfinite(z) for z in result['ci95']):
                selectivity['ci95']=[math.exp(z) for z in result['ci95']]
    goals = []
    if plan['count_mcse'] is not None:
        goals.extend(m['mcse']<=plan['count_mcse'] and m['rank_split_rhat']<1.01 for m in metrics.values())
    if plan['log_selectivity_mcse'] is not None:
        goals.append(bool(selectivity and selectivity['log']['mcse']<=plan['log_selectivity_mcse']
                          and selectivity['log']['rank_split_rhat']<1.01))
    return {'reservoir':reservoir,'counts_per_cell':metrics,'uptake_mmol_g':uptake,
            'uptake_ci95_mmol_g':uptake_intervals,
            'selectivity':selectivity,'precision_met':bool(all(goals)) if goals else None,
            'preparation_seconds':sum(b['setup_seconds'] for chain in chains for b in chain),
            'production_seconds':sum(b['production_seconds'] for chain in chains for b in chain)}


def _window_summary(windows,grouped):
    from .free_energy import HarmonicCountBias, MBAR

    biases=[HarmonicCountBias(**window) for window in windows]
    samples=[np.asarray([row for chain in chains for b in chain for row in b['counts']])
             for chains in grouped]
    counts=np.concatenate(samples)
    reduced=np.stack([b.values(counts) for b in biases])
    try:
        fit=MBAR(reduced,[len(s) for s in samples])
    except (ValueError,RuntimeError) as exc:
        return {'status':'unresolved','reason':str(exc)}
    weights=np.exp(fit.log_weights(np.zeros(len(counts))))
    x,indices=np.unique(counts@np.asarray(biases[0].coefficients),return_inverse=True)
    mass=np.bincount(indices,weights=weights)
    positive=mass>0
    f=-np.log(mass[positive]/mass[positive].max())
    return {'status':'point_estimate','coordinate':x[positive].tolist(),'relative_free_energy':f.tolist(),
            'probability':mass[positive].tolist(),'overlap':fit.overlap.tolist(),
            'overlap_gap':fit.spectral_gap,'kish_ess':float(1/(weights@weights))}
