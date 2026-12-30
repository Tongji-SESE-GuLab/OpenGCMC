import copy
import json
from pathlib import Path

import pytest

from poremc.scheduling import RunStore, make_plan


@pytest.fixture
def mixture():
    return {
        'temperature_K': 298.,
        'cell_A': [20., 20., 20.],
        'species': [
            {'name': 'CO2', 'sigma': [3.2], 'epsilon': [100.]},
            {'name': 'H2O', 'sigma': [3.1], 'epsilon': [150.]},
            {'name': 'N2', 'sigma': [3.3], 'epsilon': [90.]},
        ],
        'host': {
            'positions_A': [[5., 7., 9.]],
            'sigma_A': [3.4],
            'epsilon_K': [150.],
            'mass_amu': [65.],
        },
        'potential': {'kind': 'classical', 'cutoff_A': 8.},
        'reservoir': {'pressure_Pa': 8e5, 'mole_fractions': [.4, .6, 0.]},
        'sampling': {
            'driver': 'cpp', 'steps': 240, 'burnin': 50,
            'sample_every': 10, 'trials': 1, 'record_energy': True,
        },
        'metadata': {
            'dft_reference': {
                'default': 'r2scan-d4',
                'by_species': {'CO2': 'pbe-d3bj', 'H2O': 'rpbe-d3bj'},
                'by_mixture': [{'species': ['H2O', 'CO2'], 'level': 'r2scan-d4'}],
            },
        },
    }


def _reference(point, species, selected_by, level, incar):
    return {
        'point': point, 'species': species, 'selected_by': selected_by,
        'level': level, 'vasp_incar': incar,
    }


def test_dft_reference_is_chosen_for_each_complete_reservoir(mixture):
    reservoirs = [
        {'activities_A3_inverse': [1e-4, 0., 0.]},
        {'fugacities_Pa': [0., 3e5, 0.]},
        {'pressure_Pa': 0., 'mole_fractions': [.4, .6, 0.]},
        {'pressure_Pa': 1e5, 'mole_fractions': [.4, .5, .1]},
        {'fugacities_Pa': [0., 0., 0.]},
    ]

    assert make_plan(mixture, reservoirs=reservoirs)['dft_references'] == [
        _reference(0, ['CO2'], 'by_species', 'pbe-d3bj', {'GGA': 'PE', 'IVDW': 12}),
        _reference(1, ['H2O'], 'by_species', 'rpbe-d3bj', {'GGA': 'RP', 'IVDW': 12}),
        _reference(2, ['CO2', 'H2O'], 'by_mixture', 'r2scan-d4', {'METAGGA': 'R2SCAN', 'IVDW': 13}),
        _reference(3, ['CO2', 'H2O', 'N2'], 'default', 'r2scan-d4', {'METAGGA': 'R2SCAN', 'IVDW': 13}),
        _reference(4, [], 'default', 'r2scan-d4', {'METAGGA': 'R2SCAN', 'IVDW': 13}),
    ]

    override = {'default': 'pbe-d3bj'}
    references = make_plan(mixture, pressure_pa=[0., 8e5], dft_reference=override)['dft_references']
    assert references == [
        _reference(i, ['CO2', 'H2O'], 'default', 'pbe-d3bj', {'GGA': 'PE', 'IVDW': 12})
        for i in range(2)
    ]
    assert mixture['metadata']['dft_reference']['default'] == 'r2scan-d4'


@pytest.mark.parametrize('policy, error', [
    ({'default': 'unrecognized'}, 'levels must be one of'),
    ({'by_mixture': [
        {'species': ['CO2', 'H2O'], 'level': 'r2scan-d4'},
        {'species': ['H2O', 'CO2'], 'level': 'pbe-d3bj'},
    ]}, 'duplicate reference mixture'),
])
def test_invalid_dft_reference_fails_at_planning(tmp_path, mixture, policy, error):
    with pytest.raises(ValueError, match=error):
        RunStore(tmp_path).plan(mixture, dft_reference=policy)


def test_dft_reference_is_reported_without_changing_native_samples(tmp_path, mixture):
    store = RunStore(tmp_path)
    legacy = copy.deepcopy(mixture)
    legacy.pop('metadata')
    baseline = store.plan(legacy, replicas=2, block_steps=120)
    enabled = store.plan(mixture, replicas=2, block_steps=120, dft_reference={'default': 'rpbe-d3bj'})
    expected = [_reference(0, ['CO2', 'H2O'], 'default', 'rpbe-d3bj', {'GGA': 'RP', 'IVDW': 12})]
    assert 'dft_references' not in baseline
    assert enabled['dft_references'] == expected
    assert enabled['attempts'] == baseline['attempts'] == 580

    run_base = store.submit(baseline['plan_id'], 7812, 'unannotated')['run_id']
    run_dft = store.submit(enabled['plan_id'], 7812, 'annotated')['run_id']
    assert 'dft_references' not in store.status(run_base)
    assert store.status(run_dft)['dft_references'] == expected
    assert store.result(run_dft)['dft_references'] == expected
    for run in (run_base, run_dft):
        assert store.run_local(run)['status'] == 'completed'

    base_result = store.result(run_base)
    dft_result = store.result(run_dft)
    assert 'dft_references' not in base_result
    assert dft_result['dft_references'] == expected
    base_point = base_result['points'][0]
    dft_point = dft_result['points'][0]
    assert base_point['counts_per_cell'] == dft_point['counts_per_cell']
    assert base_point['counts_per_cell']['CO2']['draws_per_chain'] == 24
    assert base_point['uptake_mmol_g'] == dft_point['uptake_mmol_g']
    assert dft_point['uptake_mmol_g']['CO2'] > 0.
    assert dft_point['uptake_mmol_g']['H2O'] > 0.

    for base_path, dft_path in zip(base_result['artifacts'], dft_result['artifacts'], strict=True):
        base_samples = json.loads(Path(base_path).read_text())
        dft_samples = json.loads(Path(dft_path).read_text())
        for key in ('counts', 'sample_steps', 'energies_kelvin'):
            assert base_samples[key] == dft_samples[key]
        base_checkpoint = json.loads(Path(base_path).with_name('checkpoint.json').read_text())
        dft_checkpoint = json.loads(Path(dft_path).with_name('checkpoint.json').read_text())
        assert base_checkpoint['physics_id'] == dft_checkpoint['physics_id']
