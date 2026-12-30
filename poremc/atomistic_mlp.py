"""Whole-box ML inference and rigid-molecule grand-canonical energy deltas."""

from collections import OrderedDict
from functools import lru_cache
import json
import math
from pathlib import Path
from threading import RLock

import numpy as np

from .ml import AtomicConfiguration, EV_TO_K, TorchScriptEnergy
from .mlp_schedule import checkpoint_digest


_INFERENCE_LOCK = RLock()
_FORMULA_DIGITS = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
_GAS_NUMBERS = {
    'CO2': [6, 8, 8], 'CH4': [6, 1, 1, 1, 1], 'H2O': [8, 1, 1],
    'N2': [7, 7], 'H2': [1, 1], 'NH3': [7, 1, 1, 1],
    'C2H2': [6, 6, 1, 1], 'C2H4': [6, 6] + [1] * 4,
    'C2H6': [6, 6] + [1] * 6, 'C3H6': [6] * 3 + [1] * 6,
    'C3H8': [6] * 3 + [1] * 8,
}


def atomic_numbers(values, size, label):
    numbers = np.asarray(values)
    if (numbers.shape != (size,) or (size and numbers.dtype.kind not in 'iu')
            or np.any((numbers < 1) | (numbers > 118))):
        raise ValueError(f'{label} requires one real atomic number per site')
    return numbers.astype(int)


def rigid_guest_numbers(molecule, values):
    if not molecule.is_rigid or molecule.log_q_internal not in (None, 0.):
        raise ValueError(f'MLP target requires a rigid guest and unit internal partition for {molecule.name}')
    numbers = atomic_numbers(values, molecule.n_atoms, molecule.name)
    expected = _GAS_NUMBERS.get(molecule.name.upper().translate(_FORMULA_DIGITS))
    if expected is not None and sorted(numbers) != sorted(expected):
        raise ValueError(f'{molecule.name} requires its full all-atom geometry for the MLP target')
    return numbers


def _dispersion(method):
    if method is None:
        return None
    if method == 'pbe-d3bj':
        from dftd3.interface import DispersionModel, RationalDampingParam
        damping = RationalDampingParam(method='pbe', atm=False)
    else:
        from dftd4.interface import DispersionModel, DampingParam
        damping = DampingParam(method='r2scan', atm=True)
    from ase.units import Bohr, Hartree

    def energy(numbers, positions, cell):
        model = DispersionModel(numbers, positions / Bohr,
                                lattice=cell / Bohr if cell is not None else None,
                                periodic=np.full(3, cell is not None, dtype=bool))
        return float(model.get_dispersion(damping, grad=False)['energy']) * Hartree

    return energy


@lru_cache(maxsize=4)
def _load_evaluator(path, file_signature, descriptor):
    spec = json.loads(descriptor)
    if checkpoint_digest(path) != spec['checkpoint_id']:
        raise ValueError('MLP stored checkpoint content differs from the frozen plan')
    import torch

    backend, dtype, device = (spec[k] for k in ('backend', 'dtype', 'device'))
    supported = None
    if backend in ('mace', 'polarmace'):
        from ase import Atoms
        from mace.calculators import MACECalculator
        from mace.tools import torch_tools

        model = torch.load(path, map_location=device, weights_only=False)
        head = spec.get('head')
        if head is not None and head not in getattr(model, 'heads', ['Default']):
            raise ValueError(f'MLP checkpoint has no head {head!r}')
        calculator = MACECalculator(models=[model], device=device, default_dtype=dtype,
                                    model_type='PolarMACE' if backend == 'polarmace' else 'MACE',
                                    head=head, compute_stress=False)
        model = calculator.models[0]
        model.eval()
        supported = frozenset(calculator.z_table.zs)
        tensor_dtype = next(model.parameters()).dtype

        def predict(numbers, positions, cell):
            atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=cell is not None)
            batch = calculator._atoms_to_batch(atoms).to_dict()
            for key, value in batch.items():
                if torch.is_tensor(value) and value.is_floating_point():
                    batch[key] = value.to(tensor_dtype)
            with torch.no_grad(), torch_tools.default_dtype(tensor_dtype):
                energy = model(batch, compute_force=False, compute_stress=False)['energy']
            return float(energy.item()) * calculator.energy_units_to_eV
    elif backend == 'mattersim':
        from ase import Atoms
        from mattersim.forcefield import MatterSimCalculator

        calculator = MatterSimCalculator(load_path=str(path), device=device, dtype=dtype, compute_stress=False,
                                         direct_graph=True, load_training_state=False)
        model = calculator.potential.model
        model.eval()
        tensor_dtype = next(model.parameters()).dtype
        cutoff, threebody = (model.model_args[k] for k in ('cutoff', 'threebody_cutoff'))
        supported = frozenset(range(1, model.model_args['max_z'] + 1))

        def predict(numbers, positions, cell):
            atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=cell is not None)
            batch = calculator._build_graph_direct(atoms, cutoff, threebody)
            for key, value in batch.items():
                if torch.is_tensor(value) and value.is_floating_point():
                    batch[key] = value.to(tensor_dtype)
            with torch.no_grad():
                energy = calculator.potential.forward(
                    batch, include_forces=False, include_stresses=False)['total_energy']
            return float(energy.item())
    else:
        model = TorchScriptEnergy(path, device=device, dtype=dtype)

        def predict(numbers, positions, cell):
            lattice = np.zeros((3, 3)) if cell is None else cell
            return model(AtomicConfiguration(positions, numbers, lattice))

    dispersion = _dispersion(spec.get('dispersion'))

    def evaluate(numbers, positions, cell):
        if len(numbers) == 0:
            return 0.
        with _INFERENCE_LOCK:
            value = predict(numbers, positions, cell)
            if dispersion is not None:
                value += dispersion(numbers, positions, cell)
        if not math.isfinite(value):
            raise FloatingPointError('MLP must return a finite total energy in eV')
        return value

    return evaluate, supported


def load_evaluator(spec, directory):
    key = spec['checkpoint_id']
    path = (Path(directory) / key).resolve()
    stat = path.stat()
    signature = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    with _INFERENCE_LOCK:
        try:
            return _load_evaluator(str(path), signature, json.dumps(spec, sort_keys=True))
        except ImportError as exc:
            raise RuntimeError(f"MLP backend {spec['backend']} requires its inference dependencies: {exc}") from exc


class RigidMLPotential:
    """Exact target for the selected model with isolated-guest normalization.

    A bounded cache belongs to each simulation. Checkpoints share only the
    stateless predictor. Entries have already been wrapped by the sampler.
    """

    def __init__(self, species, guest_numbers, host, host_numbers, evaluate, supported=None):
        self.indices = {m.name: i for i, m in enumerate(species)}
        self.guest_numbers = guest_numbers
        self.host_positions = host.positions
        self.host_numbers = host_numbers
        self.cell = host.cell
        if supported is not None:
            missing = set(np.concatenate([host_numbers, *guest_numbers])).difference(supported)
            if missing:
                raise ValueError(f'MLP checkpoint does not support atomic numbers {sorted(missing)}')
        self.evaluate = evaluate
        self.model_calls = 0
        self.cache_hits = 0
        self._cache = OrderedDict()
        self.isolated_eV = [
            self._predict(z, m.rigid_positions if m.rigid_positions is not None else np.zeros((1, 3)), None)
            for m, z in zip(species, guest_numbers)
        ]
        self.host_eV = self._box_energy([])

    def _predict(self, numbers, positions, cell):
        if not len(numbers):
            return 0.
        self.model_calls += 1
        return self.evaluate(numbers, positions, cell)

    @property
    def profile(self):
        return {'model_calls': self.model_calls, 'cache_hits': self.cache_hits}

    def _box_energy(self, entries):
        # Applying the same canonical ordering to both directions also lets
        # the accepted box be reused for the next move or energy observation.
        ordered = sorted(((s, np.asarray(x, dtype=float).tobytes(), x) for s, x in entries),
                         key=lambda item: item[:2])
        key = tuple((s, data) for s, data, _ in ordered)
        if key in self._cache:
            self.cache_hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        positions = np.concatenate([self.host_positions, *(x for _, _, x in ordered)])
        numbers = np.concatenate([self.host_numbers, *(self.guest_numbers[s] for s, _, _ in ordered)])
        energy = self._predict(numbers, positions, self.cell)
        self._cache[key] = energy
        if len(self._cache) > 4:
            self._cache.popitem(last=False)
        return energy

    def move_energy_delta(self, molecule, old, new, entries):
        sid = self.indices[molecule.name]
        before = self._box_energy(entries if old is None else [*entries, (sid, old)])
        after = self._box_energy(entries if new is None else [*entries, (sid, new)])
        reference = ((new is not None) - (old is not None)) * self.isolated_eV[sid]
        return EV_TO_K * math.fsum((after, -before, -reference))

    def molecule_energy(self, coordinates, molecule, entries):
        return self.move_energy_delta(molecule, None, coordinates, entries)

    def total_energy(self, entries):
        values = (self._box_energy(entries), -self.host_eV, *(-self.isolated_eV[s] for s, _ in entries))
        return EV_TO_K * math.fsum(values)
