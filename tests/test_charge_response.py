"""Check seven fixed-geometry charge assignments against full Ewald evaluation."""

import numpy as np
import pytest

from poremc.electrode import GaussianElectrodes
from poremc.hydration import (
    MolecularHamiltonian,
    MolecularState,
    MolecularTemplate,
    Molecule,
    spce_water,
)
from poremc.reaction_cache import LocalChargeResponse


@pytest.mark.parametrize("slab", [False, True])
@pytest.mark.parametrize("with_electrode", [False, True])
def test_charge_response_and_cache_lifetime(slab, with_electrode):
    cell = np.diag([24.0, 24.0, 48.0])
    electrodes = None
    if with_electrode:
        xyz = [
            [x, y, z]
            for z in (12.0, 36.0)
            for x in (4.0, 12.0, 20.0)
            for y in (4.0, 12.0, 20.0)
        ]
        electrodes = GaussianElectrodes(
            np.asarray(xyz),
            np.repeat([-0.05, 0.05], 9),
            cell,
            8.0,
            alpha=0.3,
            kmax=3,
            dielectric=1.0,
            width=1.0,
            slab=slab,
        )
    states = [
        MolecularState(str(i), q, (3.0, 3.0, 0.0), (50.0, 50.0, 0.0))
        for i, q in enumerate(np.linspace([0.4, -0.6, 0.2], [0.3, -0.9, -0.4], 7))
    ]
    solute = MolecularTemplate("site", [[0, 0, 0], [1.3, 0, 0], [1.8, 0.6, 0]], states)
    water = spce_water()
    h = MolecularHamiltonian(
        [water, solute],
        cell,
        cutoff=8,
        alpha=0.3,
        kmax=3,
        electrodes=electrodes,
        slab=slab,
    )
    try:
        h.set_molecules(
            [
                Molecule(0, 0, water.geometry + [7, 9, 20]),
                Molecule(1, 0, solute.geometry + [12, 12, 25]),
            ]
        )
        cache = LocalChargeResponse(h, 1)
        direct = []
        for i in range(len(states)):
            candidate = h.molecules[1].clone()
            candidate.state = i
            direct.append(h.propose([1], [candidate])["delta_energy"])
        np.testing.assert_allclose(
            cache.deltas(range(len(states))), direct, atol=2e-8, rtol=1e-11
        )
        displaced = h.molecules[0].clone()
        displaced.positions += 0.01
        h.commit(h.propose([0], [displaced]))
        with pytest.raises(ValueError, match="stale"):
            cache.deltas([0, 1])
    finally:
        h.close()
