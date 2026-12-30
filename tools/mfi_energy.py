"""Full signed finite-Ewald reference for rigid, neutral MFI mixtures."""

import itertools
import math

import numpy as np
from scipy.special import erfc

COULOMB_K_ANGSTROM = 167100.94689828736


class MFIEnergy:
    def __init__(self, potential):
        self.cell = potential.cell
        self.inverse = np.linalg.inv(self.cell)
        self.volume = np.linalg.det(self.cell)
        self.cutoff = potential.cutoff
        self.alpha = potential.alpha
        self.host_positions = potential.host_positions
        self.host_sigma = potential.host_sigma
        self.host_epsilon = potential.host_epsilon
        self.species = [(m.sigma, m.epsilon, m.charge) for m in potential.species]
        if (
            potential.coulomb != "ewald"
            or potential.shifted is not True
            or not all(m.is_rigid for m in potential.species)
            or np.any(potential.host_charge)
            or not np.allclose(
                self.cell, np.diag(np.diag(self.cell)), rtol=0, atol=1e-12
            )
            or not all(abs(q.sum()) < 1e-12 for _, _, q in self.species)
        ):
            raise ValueError(
                "Expected the neutral orthorhombic MFI and rigid neutral guests"
            )
        modes = itertools.product(*(range(-k, k + 1) for k in potential.ewald.kmax))
        self.k = 2 * np.pi * np.array([n for n in modes if any(n)]) @ self.inverse.T
        k2 = np.einsum("ij,ij->i", self.k, self.k)
        self.weight = (
            COULOMB_K_ANGSTROM
            * 2
            * np.pi
            / self.volume
            * np.exp(-k2 / (4 * self.alpha**2))
            / k2
        )

    def distances(self, displacement):
        fraction = displacement @ self.inverse
        return np.linalg.norm((fraction - np.rint(fraction)) @ self.cell, axis=-1)

    def pair_lj(self, r, sigma, epsilon):
        u = (sigma / r) ** 6
        c = (sigma / self.cutoff) ** 6
        return 4 * epsilon * (u * u - u - c * c + c)

    def evaluate(self, entries):
        if not entries:
            return 0.0
        xyz = np.concatenate([positions for _, positions in entries])
        molecule = np.repeat(np.arange(len(entries)), [len(x) for _, x in entries])
        sigma, epsilon, charge = (
            np.concatenate(parameters)
            for parameters in zip(*(self.species[s] for s, _ in entries))
        )

        r = self.distances(xyz[:, None, :] - self.host_positions[None, :, :])
        a, b = np.where(r < self.cutoff)
        host_lj = self.pair_lj(
            r[a, b],
            (sigma[a] + self.host_sigma[b]) / 2,
            np.sqrt(epsilon[a] * self.host_epsilon[b]),
        ).sum()

        a, b = np.triu_indices(len(xyz), 1)
        r = self.distances(xyz[a] - xyz[b])
        intermolecular = molecule[a] != molecule[b]
        near = intermolecular & (r < self.cutoff)
        i, j, distance = a[near], b[near], r[near]
        guest_lj = self.pair_lj(
            distance, (sigma[i] + sigma[j]) / 2, np.sqrt(epsilon[i] * epsilon[j])
        ).sum()
        real = COULOMB_K_ANGSTROM * np.sum(
            charge[i] * charge[j] * erfc(self.alpha * distance) / distance
        )

        i, j = a[~intermolecular], b[~intermolecular]
        distance = np.linalg.norm(xyz[i] - xyz[j], axis=1)
        if np.any(distance >= self.cutoff):
            raise ValueError("Unexpected rigid intramolecular separation")
        exclusion = COULOMB_K_ANGSTROM * np.sum(
            charge[i] * charge[j] * (erfc(self.alpha * distance) - 1) / distance
        )
        active = charge != 0
        phase = xyz[active] @ self.k.T
        structure = charge[active] @ np.cos(phase) + 1j * (
            charge[active] @ np.sin(phase)
        )
        reciprocal = np.sum(self.weight * np.abs(structure) ** 2)
        self_term = (
            -COULOMB_K_ANGSTROM
            * self.alpha
            / math.sqrt(math.pi)
            * np.dot(charge, charge)
        )
        return float(host_lj + guest_lj + real + exclusion + reciprocal + self_term)


def energy_record(oracle, entries, native_K, temperature):
    reference_K = oracle.evaluate(entries)
    error_K = abs(native_K - reference_K)
    budget_K = 1e-6 + 1e-9 * abs(reference_K)
    return dict(
        native_K=native_K,
        reference_K=reference_K,
        absolute_error_K=error_K,
        absolute_error_kBT_per_guest=error_K / (temperature * max(1, len(entries))),
        tolerance_K=budget_K,
        passed=math.isfinite(error_K) and error_K <= budget_K,
    )
