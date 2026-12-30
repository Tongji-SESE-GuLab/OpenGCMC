"""Audit saved CPU Dense-Ewald states by solving the finite Ewald model from coordinates."""

import argparse
import csv
import itertools
import json
import os
from pathlib import Path

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from scipy.special import erf, erfc

BASE = Path(__file__).resolve().parent
CK = 167100.94689828736  # K Å e^-2
ENERGY_TOLERANCE_K = 1.0e-7
SPECTRUM_TOLERANCE_E = 1.0e-7


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DirectEnergy:
    """Host-relative energy with direct Cartesian pair sums and an explicit ±k grid."""

    def __init__(self, model):
        self.cell = np.array(model["cell_A"])
        self.inverse = np.linalg.inv(self.cell)
        if not np.allclose(
            self.cell @ self.cell.T, np.diag(np.diag(self.cell @ self.cell.T))
        ):
            raise ValueError(
                "This audit uses fractional minimum images in an orthogonal cell"
            )
        potential = model["potential"]
        assert potential["coulomb"] == "ewald" and potential["shifted"]
        self.alpha = potential["alpha"]
        self.cutoff = potential["cutoff_A"]
        self.host_xyz = np.array(model["host"]["positions_A"])
        self.host_sigma = np.array(model["host"]["sigma_A"])
        self.host_eps = np.array(model["host"]["epsilon_K"])
        self.host_q = np.array(model["host"]["charge_e"])
        assert abs(self.host_q.sum()) < 1.0e-9
        self.species = model["species"]
        self.atom_counts = np.array([len(m["charge"]) for m in self.species])
        assert all(abs(sum(m["charge"])) < 1.0e-12 for m in self.species)
        limits = np.broadcast_to(potential["kmax"], (3,))
        bins = [range(-limit, limit + 1) for limit in limits]
        triplets = np.array([k for k in itertools.product(*bins) if k != (0, 0, 0)])
        self.k = triplets @ (2 * np.pi * self.inverse.T)
        self.half_mask = np.array([tuple(k) > (0, 0, 0) for k in triplets])
        norm_sq = np.einsum("ij,ij->i", self.k, self.k)
        volume = abs(np.linalg.det(self.cell))
        self.weights = (
            (2 * np.pi * CK / volume) * np.exp(-norm_sq / (4 * self.alpha**2)) / norm_sq
        )
        self.host_spectrum = self.structure_factors(self.host_xyz, self.host_q)
        self.self_factor = -CK * self.alpha / np.sqrt(np.pi)

    def structure_factors(self, xyz, charge):
        return charge @ np.exp(1j * (xyz @ self.k.T))

    def minimum_image_distances(self, a, b):
        fractional = (a[:, None, :] - b[None, :, :]) @ self.inverse
        return np.linalg.norm((fractional - np.rint(fractional)) @ self.cell, axis=2)

    def real_terms(self, xyz_a, xyz_b, params_a, params_b, inclusion=None):
        d = self.minimum_image_distances(xyz_a, xyz_b)
        included = d < self.cutoff
        if inclusion is not None:
            included &= inclusion
        a, b = np.nonzero(included)
        r = d[a, b]
        sigma_a, eps_a, q_a = params_a
        sigma_b, eps_b, q_b = params_b
        sg = (sigma_a[a] + sigma_b[b]) / 2
        power_6 = (sg / r) ** 6
        shifted_6 = (sg / self.cutoff) ** 6
        lj = (
            4
            * np.sqrt(eps_a[a] * eps_b[b])
            * (power_6 * (power_6 - 1) - shifted_6 * (shifted_6 - 1))
        )
        ewald = CK * q_a[a] * q_b[b] * erfc(self.alpha * r) / r
        return lj.sum(), ewald.sum()

    def evaluate(self, xyz, species, spectrum):
        """Evaluate every energy contribution without opening a native sampler."""
        sizes = self.atom_counts[species]
        molecule_ids = np.repeat(np.arange(len(species)), sizes)
        assert len(molecule_ids) == len(xyz)
        guest_sg, guest_eps, guest_q = (
            np.concatenate([self.species[i][key] for i in species])
            for key in ("sigma", "epsilon", "charge")
        )
        guest_params = (guest_sg, guest_eps, guest_q)
        lj_hg, real_hg = self.real_terms(
            xyz,
            self.host_xyz,
            guest_params,
            (self.host_sigma, self.host_eps, self.host_q),
        )
        lj_gg, real_gg = self.real_terms(
            xyz,
            xyz,
            guest_params,
            guest_params,
            molecule_ids[:, None] > molecule_ids[None, :],
        )
        first, second = np.nonzero(
            np.tril(molecule_ids[:, None] == molecule_ids[None, :], k=-1)
        )
        intramolecular_r = np.linalg.norm(xyz[first] - xyz[second], axis=1)
        exclusions = -CK * np.sum(
            guest_q[first]
            * guest_q[second]
            * erf(self.alpha * intramolecular_r)
            / intramolecular_r,
        )
        self_energy = self.self_factor * np.dot(guest_q, guest_q)
        state_spectrum = self.host_spectrum + self.structure_factors(xyz, guest_q)
        exact_half = state_spectrum[self.half_mask]
        if spectrum.shape != exact_half.shape:
            raise ValueError("Unexpected spectrum length")
        exact_reciprocal = self.weights @ (
            np.abs(state_spectrum) ** 2 - np.abs(self.host_spectrum) ** 2
        )
        reciprocal_delta = (
            2
            * self.weights[self.half_mask]
            @ (np.abs(spectrum) ** 2 - np.abs(exact_half) ** 2)
        )
        total = (
            lj_hg
            + lj_gg
            + real_hg
            + real_gg
            + exclusions
            + self_energy
            + exact_reciprocal
        )
        return dict(
            exact_energy_K=float(total),
            host_guest_LJ_K=float(lj_hg),
            guest_guest_LJ_K=float(lj_gg),
            host_guest_real_K=float(real_hg),
            guest_guest_real_K=float(real_gg),
            reciprocal_K=float(exact_reciprocal),
            intramolecular_exclusion_K=float(exclusions),
            self_energy_K=float(self_energy),
            cached_spectrum_error_e=float(np.max(np.abs(spectrum - exact_half))),
            cached_reciprocal_error_K=float(reciprocal_delta),
        )

    def particle_coordinates(self, xyz, species):
        """Index each molecule by its species and exact saved coordinates."""
        boundaries = np.r_[0, np.cumsum(self.atom_counts[species])]
        return {
            (int(sid), tuple(xyz[lo:hi].ravel()))
            for sid, lo, hi in zip(species, boundaries[:-1], boundaries[1:])
        }

    def molecule_fourier(self, particle_keys):
        return sum(
            (
                self.structure_factors(
                    np.array(points).reshape(-1, 3),
                    np.array(self.species[sid]["charge"]),
                )
                for sid, points in particle_keys
            ),
            start=np.zeros(len(self.k), np.complex128),
        )

    def one_step_fourier(self, event, archive):
        previous, current = [
            self.particle_coordinates(
                archive[f"{step}_coords_A"], archive[f"{step}_species"]
            )
            for step in (event["before"], event["after"])
        ]
        added, removed = current - previous, previous - current
        expected = dict(insert=(1, 0), delete=(0, 1), translate=(1, 1), rotate=(1, 1))
        sizes = expected[event["move"]] if event["accepted"] else (0, 0)
        assert (len(added), len(removed)) == sizes
        species = {i for i, _ in added | removed}
        assert len(species) == int(event["accepted"])
        independent_delta = self.molecule_fourier(added) - self.molecule_fourier(
            removed
        )
        before = archive[f"{event['before']}_spectrum_e"]
        after = archive[f"{event['after']}_spectrum_e"]
        discrepancy = np.max(
            np.abs((after - before) - independent_delta[self.half_mask])
        )
        moved_species = next(iter(species), None)
        return dict(
            species_moved=self.species[moved_species]["name"]
            if moved_species is not None
            else "",
            cached_spectrum_change_error_e=float(discrepancy),
        )


def evaluate_seed(reader, data, archive, refreshes):
    seed = data["seed"]
    records = {}
    for step_text, state in data["states"].items():
        step = int(step_text)
        xyz = archive[f"{step}_coords_A"]
        species = archive[f"{step}_species"]
        spectrum = archive[f"{step}_spectrum_e"]
        assert np.array_equal(np.bincount(species, minlength=2), state["counts"])
        terms = reader.evaluate(xyz, species, spectrum)
        category = next(
            (
                c
                for offset, c in (
                    (-1, "before_refresh"),
                    (0, "at_refresh"),
                    (1, "after_refresh"),
                )
                if step - offset in refreshes
            ),
            "move_audit",
        )
        records[step] = dict(
            seed=seed,
            step=step,
            category=category,
            CO2=state["counts"][0],
            CH4=state["counts"][1],
            tracked_energy_K=state["tracked_energy_K"],
            **terms,
            tracked_minus_rebuilt_K=state["tracked_energy_K"] - terms["exact_energy_K"],
        )
    events = []
    for event in data["events"]:
        before, after = (records[event[k]] for k in ("before", "after"))
        assert event["after"] == event["before"] + 1
        native_delta = after["tracked_energy_K"] - before["tracked_energy_K"]
        exact_delta = after["exact_energy_K"] - before["exact_energy_K"]
        if not event["accepted"]:
            assert native_delta == exact_delta == 0.0
        events.append(
            dict(
                seed=seed,
                **event,
                tracked_delta_K=native_delta,
                independent_delta_K=exact_delta,
                delta_error_K=native_delta - exact_delta,
                **reader.one_step_fourier(event, archive),
            )
        )
    return list(records.values()), events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.raw / "environment.json").read_text())
    reader = DirectEnergy(json.loads((BASE / "ir_mof1_binary_100bar.json").read_text()))
    all_points, all_events, all_totals, end_differences = [], [], [], []
    local_attempts_audited = 0
    local_rejections_audited = 0
    for seed in metadata["seeds"]:
        data = json.loads((args.raw / f"seed_{seed}.json").read_text())
        with np.load(args.raw / f"seed_{seed}.npz", allow_pickle=False) as archive:
            points, events = evaluate_seed(
                reader, data, archive, metadata["checkpoint_triplets"]
            )
        all_points.extend(points)
        all_events.extend(events)
        local_attempts_audited += data["local_attempts_audited"]
        end = data["audit_start"] + data["local_attempts_audited"]
        counters_end = data["states"][str(end)]["counters"]
        accepted = sum(
            counters_end[m]["accepted"] - c["accepted"]
            for m, c in data["counters_before"].items()
        )
        local_rejections_audited += data["local_attempts_audited"] - accepted
        end_differences.append(
            dict(
                seed=seed,
                first_signed_error_K=points[0]["tracked_minus_rebuilt_K"],
                last_signed_error_K=points[-1]["tracked_minus_rebuilt_K"],
                signed_error_change_K=points[-1]["tracked_minus_rebuilt_K"]
                - points[0]["tracked_minus_rebuilt_K"],
            )
        )
        for move, after in data["counters_final"].items():
            before = data["counters_before"][move]
            attempted = after["attempted"] - before["attempted"]
            accepted = after["accepted"] - before["accepted"]
            all_totals.append(
                dict(
                    seed=seed,
                    move=move,
                    attempted=attempted,
                    accepted=accepted,
                    rejected=attempted - accepted,
                )
            )
    write_csv(args.output / "checkpoints.csv", all_points)
    write_csv(args.output / "one_step_transitions.csv", all_events)
    write_csv(args.output / "move_totals_after_audit_start.csv", all_totals)
    write_csv(args.output / "first_last_error.csv", end_differences)

    def maximum(rows, key):
        return max(abs(r[key]) for r in rows)

    summary = dict(
        chain_count=len(metadata["seeds"]),
        last_attempt_per_chain=max(r["step"] for r in all_points),
        post_start_attempts=sum(r["attempted"] for r in all_totals),
        post_start_accepted=sum(r["accepted"] for r in all_totals),
        post_start_rejected=sum(r["rejected"] for r in all_totals),
        total_checkpoints=len(all_points),
        scheduled_refresh_checkpoints=sum(
            r["category"] != "move_audit" for r in all_points
        ),
        total_single_step_attempts_audited=local_attempts_audited,
        same_state_after_single_step_rejections=local_rejections_audited,
        explicit_one_step_differences=len(all_events),
        minimum_N=min(r["CO2"] + r["CH4"] for r in all_points),
        maximum_N=max(r["CO2"] + r["CH4"] for r in all_points),
        max_absolute_energy_discrepancy_K=maximum(
            all_points, "tracked_minus_rebuilt_K"
        ),
        max_absolute_energy_discrepancy_kBT=maximum(
            all_points, "tracked_minus_rebuilt_K"
        )
        / 323,
        max_absolute_cached_spectrum_discrepancy_e=maximum(
            all_points, "cached_spectrum_error_e"
        ),
        max_absolute_cached_reciprocal_discrepancy_K=maximum(
            all_points, "cached_reciprocal_error_K"
        ),
        max_absolute_accepted_move_delta_discrepancy_K=maximum(
            [r for r in all_events if r["accepted"]],
            "delta_error_K",
        ),
        max_absolute_first_to_last_signed_error_change_K=maximum(
            end_differences, "signed_error_change_K"
        ),
        max_absolute_accepted_move_spectrum_change_discrepancy_e=maximum(
            [r for r in all_events if r["accepted"]],
            "cached_spectrum_change_error_e",
        ),
    )
    by_phase = {}
    for label in sorted({r["category"] for r in all_points}):
        selected = [r for r in all_points if r["category"] == label]
        by_phase[label] = dict(
            configurations=len(selected),
            max_absolute_energy_discrepancy_K=maximum(
                selected, "tracked_minus_rebuilt_K"
            ),
            max_absolute_cached_spectrum_discrepancy_e=maximum(
                selected, "cached_spectrum_error_e"
            ),
        )
    summary["by_phase"] = by_phase
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    assert summary["max_absolute_energy_discrepancy_K"] <= ENERGY_TOLERANCE_K
    assert summary["max_absolute_cached_spectrum_discrepancy_e"] <= SPECTRUM_TOLERANCE_E


if __name__ == "__main__":
    main()
