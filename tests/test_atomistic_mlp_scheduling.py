"""Check selected ML Hamiltonians through planned, resumed GCMC blocks."""

import copy
from pathlib import Path
import shlex

import numpy as np
import pytest

from poremc import atomistic_mlp
from poremc.io import Framework
from poremc.ml import EV_TO_K
from poremc.scheduling import RunStore, _read, make_plan
from poremc.topology import Molecule


def _energy(numbers, positions, cell):
    """Use a large atomic baseline, a nonadditive term and periodic geometry."""
    baseline = -15. * numbers.sum() + .002 * len(numbers) ** 2
    if cell is None:
        return baseline
    fractions = positions @ np.linalg.inv(cell)
    return baseline + .001 * np.cos(2 * np.pi * fractions).sum()


@pytest.fixture
def deck():
    co2 = {
        'name': 'CO2', 'sigma': [0.] * 3, 'epsilon': [0.] * 3,
        'atomic_numbers': [6, 8, 8], 'rigid_positions': [[0, 0, 0], [1.16, 0, 0], [-1.16, 0, 0]],
    }
    ch4 = {
        'name': 'CH4', 'sigma': [0.] * 5, 'epsilon': [0.] * 5,
        'atomic_numbers': [6, 1, 1, 1, 1],
        'rigid_positions': [[0, 0, 0], [.63, .63, .63], [.63, -.63, -.63],
                            [-.63, .63, -.63], [-.63, -.63, .63]],
    }
    return {
        'temperature_K': 300., 'cell_A': [20.] * 3, 'species': [co2, ch4],
        'potential': {'kind': 'classical', 'cutoff_A': 8.},
        'host': {'positions_A': [[7., 7., 7.]], 'atomic_numbers': [14], 'mass_amu': [28.]},
        'reservoir': {'pressure_Pa': 1.e6, 'mole_fractions': [.5, .5]},
        'sampling': {'driver': 'python', 'steps': 40, 'burnin': 6, 'sample_every': 2, 'trials': 2},
    }


def test_full_box_delta_is_reversible_and_subtracts_isolated_guest(deck):
    molecules = [Molecule.from_dict({k: v for k, v in guest.items() if k != 'atomic_numbers'})
                 for guest in deck['species']]
    guests = [np.asarray(g['atomic_numbers']) for g in deck['species']]
    host = Framework(np.diag(deck['cell_A']), np.asarray(deck['host']['positions_A']),
                     np.zeros(1), np.zeros(1), np.zeros(1), ['Si'], 28.)
    host_numbers = np.array([14])
    target = atomistic_mlp.RigidMLPotential(molecules, guests, host, host_numbers, _energy)
    occupied = [(0, molecules[0].rigid_positions + 4.)]
    old = molecules[1].rigid_positions + 6.
    new = old + [1., 2., 3.]

    total_energies = {}
    for label, coords in [('old', old), ('new', new)]:
        box = _energy(np.concatenate([host_numbers, *guests]),
                      np.concatenate([host.positions, occupied[0][1], coords]), host.cell)
        total_energies[label] = EV_TO_K * (
            box - _energy(host_numbers, host.positions, host.cell)
            - _energy(guests[0], molecules[0].rigid_positions, None)
            - _energy(guests[1], molecules[1].rigid_positions, None)
        )
        assert target.total_energy([*occupied, (1, coords)]) == pytest.approx(total_energies[label])
    insert = target.move_energy_delta(molecules[1], None, old, occupied)
    delete = target.move_energy_delta(molecules[1], old, None, occupied)
    translate = target.move_energy_delta(molecules[1], old, new, occupied)
    assert insert == pytest.approx(total_energies['old'] - target.total_energy(occupied))
    assert delete == pytest.approx(-insert)
    assert translate == pytest.approx(total_energies['new'] - total_energies['old'])
    before = target.profile
    result = target.total_energy([(1, old), *occupied])
    assert result == pytest.approx(total_energies['old'])
    assert target.profile == {'model_calls': before['model_calls'], 'cache_hits': before['cache_hits'] + 1}


def test_mlp_policy_routes_pure_and_whole_mixed_states(deck):
    baseline = make_plan(deck)
    deck['metadata'] = {'mlp': {
        'default': False,
        'by_species': {'CO2': 'umof-mh', 'CH4': 'methane-checkpoint'},
        'by_mixture': [{'species': ['CH4', 'CO2'], 'model': 'whole-box'}],
    }}
    rows = [
        {'activities_A3_inverse': [.01, 0.]},
        {'fugacities_Pa': [0., 1.e6]},
        {'pressure_Pa': 0., 'mole_fractions': [.1, .9]},
        {'activities_A3_inverse': [0., 0.]},
    ]
    plan = make_plan(deck, reservoirs=rows)
    assert [(row['point'], row['model'], row['selected_by'], row['species'])
            for row in plan['mlp_models']] == [
        (0, 'umof-mh', 'by_species', ['CO2']),
        (1, 'methane-checkpoint', 'by_species', ['CH4']),
        (2, 'whole-box', 'by_mixture', ['CH4', 'CO2']),
        (3, None, 'default', []),
    ]
    assert make_plan(deck, mlp=False) == baseline
    assert 'mlp' in deck['metadata']

    duplicate = copy.deepcopy(deck['metadata']['mlp'])
    duplicate['by_mixture'].append({'species': ['CO2', 'CH4'], 'model': 'other'})
    with pytest.raises(ValueError, match='duplicate'):
        make_plan(deck, mlp=duplicate)
    deck['species'][1] = {'name': 'CH4', 'sigma': [3.7], 'epsilon': [148.], 'atomic_numbers': [6]}
    with pytest.raises(ValueError, match='all-atom'):
        make_plan(deck)


@pytest.mark.parametrize('backend', ['local', 'slurm'])
def test_frozen_mlp_is_used_after_restart_with_no_source_file(tmp_path, monkeypatch, deck, backend):
    checkpoint = tmp_path / 'test-model'
    checkpoint.write_bytes(b'trusted test checkpoint')
    store = RunStore(tmp_path / 'runs', mlp_registry={
        'toy': {'file': str(checkpoint), 'backend': 'torchscript'},
    })
    plan = store.plan(deck, mlp={'default': 'toy'}, replicas=1, block_steps=20)
    selected = plan['mlp_models'][0]
    assert selected['model'] == 'toy'
    checkpoint.unlink()

    def load(spec, directory):
        assert spec['checkpoint_id'] == selected['checkpoint_id']
        assert (Path(directory) / spec['checkpoint_id']).read_bytes() == b'trusted test checkpoint'
        return _energy, frozenset({1, 6, 8, 14})

    monkeypatch.setattr(atomistic_mlp, 'load_evaluator', load)
    run = store.submit(plan['plan_id'], 712, 'selected-mlp')['run_id']
    if backend == 'local':
        state = store.run_local(run)
    else:
        from poremc import slurm

        def dispatch(*command):
            assert command[0] == 'sbatch'
            assert '--gres=gpu:1' not in command
            manifest = Path(shlex.split(command[-1])[-1])
            monkeypatch.setenv('SLURM_ARRAY_TASK_ID', '0')
            slurm.run_array_item(manifest)
            return '4125'

        monkeypatch.setattr(slurm, '_command', dispatch)
        state = slurm.run_slurm(store, run)
    assert state['status'] == 'completed'
    result = store.result(run)
    assert result['mlp_models'] == [selected]
    artifacts = result['artifacts']
    assert len(artifacts) == 2
    samples = [_read(path) for path in artifacts]
    states = [_read(Path(path).with_name('checkpoint.json')) for path in artifacts]
    assert [s['step_count'] for s in states] == [26, 46]
    assert [s['sample_steps'][0] for s in samples] == [8, 28]
    assert states[0]['physics_id'] == states[1]['physics_id']
    assert all(s['requires_target_potential'] for s in states)
    assert all(sample['mlp_model'] == selected for sample in samples)
    assert all(sample['mlp_profile']['cache_hits'] > 0 for sample in samples)
    assert samples[-1]['acceptance']['insert']['stage2_attempted'] > 0
    assert any(energy != 0. for sample in samples for energy in sample['energies_kelvin'])
