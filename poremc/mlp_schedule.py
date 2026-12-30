"""Resolve a whole-box ML potential and freeze its trusted checkpoint."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from .dft_reference import _reservoir_species


_PRESETS = {
    'umof-mh': {'backend': 'mace', 'head': 'r2scan+d4'},
    'umof-polar': {'backend': 'polarmace', 'head': 'r2scan+d4'},
    'mace-dac-1': {'backend': 'mace'},
    'mace-mp-0': {'backend': 'mace'},
    'mace-mp-0-d3bj': {'backend': 'mace', 'dispersion': 'pbe-d3bj'},
    'mattersim-1m': {'backend': 'mattersim'},
    'mattersim-1m-d3bj': {'backend': 'mattersim', 'dispersion': 'pbe-d3bj'},
}


def _model_id(value):
    if value is False:
        return None
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError('MLP model must be a registry ID or false')
    return value


def plan_mlp_models(policy, species, reservoirs, initial_particles=()):
    """Choose one model for every state point without importing inference packages."""
    if not isinstance(policy, dict) or set(policy) - {'default', 'by_species', 'by_mixture'}:
        raise ValueError('mlp accepts default, by_species and by_mixture')
    default = _model_id(policy.get('default', 'umof-mh'))
    pure = policy.get('by_species', {})
    mixtures = policy.get('by_mixture', [])
    if (not isinstance(pure, dict) or not all(isinstance(k, str) and k for k in pure)
            or not isinstance(mixtures, list)):
        raise ValueError('mlp.by_species must be a map and mlp.by_mixture must be a list')
    pure = {gas: _model_id(model) for gas, model in pure.items()}
    mixed = {}
    for entry in mixtures:
        if not isinstance(entry, dict) or set(entry) != {'species', 'model'}:
            raise ValueError('each MLP mixture requires species and model')
        names = entry['species']
        if (not isinstance(names, list) or len(names) < 2
                or not all(isinstance(name, str) and name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('MLP mixtures require at least two distinct species names')
        key = tuple(sorted(names))
        if key in mixed:
            raise ValueError(f'duplicate MLP mixture {key}')
        mixed[key] = _model_id(entry['model'])
    names = [row['name'] for row in species]
    loaded = set()
    for particle in initial_particles:
        index = int(particle['species'])
        if not 0 <= index < len(names):
            raise ValueError('invalid initial species index')
        loaded.add(names[index])
    choices = []
    for point, reservoir in enumerate(reservoirs):
        active = tuple(sorted(loaded.union(_reservoir_species(names, reservoir))))
        model, selected_by = default, 'default'
        if len(active) == 1 and active[0] in pure:
            model, selected_by = pure[active[0]], 'by_species'
        elif active in mixed:
            model, selected_by = mixed[active], 'by_mixture'
        choices.append({'point': point, 'species': list(active), 'selected_by': selected_by,
                        'model': model})
    return choices


def normalize_model(name, entry):
    if isinstance(entry, str):
        entry = {'file': entry}
    if not isinstance(entry, dict) or set(entry) - {
        'file', 'backend', 'head', 'dispersion', 'dtype', 'device',
    }:
        raise ValueError(f'invalid MLP registry entry for {name}')
    spec = {'dtype': 'float64', 'device': 'cpu', **_PRESETS.get(name, {}), **entry}
    if spec.get('backend') not in ('mace', 'polarmace', 'mattersim', 'torchscript'):
        raise ValueError(f'unsupported MLP backend for {name}')
    if not isinstance(spec.get('file'), str) or not spec['file']:
        raise ValueError(f'MLP registry entry {name} requires a local model file')
    if spec.get('head') is not None and (
        spec['backend'] not in ('mace', 'polarmace')
        or not isinstance(spec['head'], str) or not spec['head']
    ):
        raise ValueError(f'invalid MLP head for {name}')
    if spec.get('dispersion') not in (None, 'pbe-d3bj', 'r2scan-d4'):
        raise ValueError(f'invalid MLP dispersion correction for {name}')
    if spec.get('dispersion') and (
        name in ('umof-mh', 'umof-polar', 'mace-dac-1')
        or '+' in (spec.get('head') or '')
    ):
        raise ValueError(f'{name} already learns dispersion from its reference labels')
    if spec['dtype'] not in ('float32', 'float64'):
        raise ValueError(f'invalid MLP dtype for {name}')
    if spec['device'] not in ('cpu', 'cuda', 'cuda:0'):
        raise ValueError(f'invalid MLP device for {name}')
    return spec


def checkpoint_digest(path):
    with Path(path).open('rb') as file:
        digest = hashlib.blake2b(digest_size=32)
        for part in iter(lambda: file.read(2**20), b''):
            digest.update(part)
    return digest.hexdigest()


def freeze_models(choices, registry, destination):
    selected = sorted({choice['model'] for choice in choices if choice['model'] is not None})
    if not selected:
        return {}
    if registry is None:
        raise ValueError('MLP selection requires a trusted model registry')
    base = Path.cwd()
    if isinstance(registry, (str, os.PathLike)):
        registry_path = Path(registry).resolve()
        base = registry_path.parent
        registry = json.loads(registry_path.read_text(encoding='utf-8'))
    if not isinstance(registry, dict):
        raise ValueError('MLP registry must map model IDs to checkpoint descriptions')
    output = {}
    destination.mkdir(parents=True, exist_ok=True)
    for name in selected:
        if name not in registry:
            raise ValueError(f'MLP model {name} is not in the trusted registry')
        spec = normalize_model(name, registry[name])
        source = base / spec.pop('file')
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as temp:
            staged = Path(temp.name)
            try:
                with source.open('rb') as file:
                    digest = hashlib.blake2b(digest_size=32)
                    for part in iter(lambda: file.read(2**20), b''):
                        digest.update(part)
                        temp.write(part)
                if not temp.tell():
                    raise ValueError(f'empty checkpoint for MLP model {name}')
                temp.flush()
                os.fsync(temp.fileno())
                key = digest.hexdigest()
                frozen = destination / key
                if not frozen.exists() or checkpoint_digest(frozen) != key:
                    os.replace(staged, frozen)
                output[name] = {**spec, 'checkpoint_id': key}
            finally:
                staged.unlink(missing_ok=True)
    return output
