"""Compare local deletion normalization with direct periodic reconstruction."""

from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.spatial import cKDTree

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
output = parser.parse_args().output
output.mkdir(parents=True, exist_ok=False)
z = np.load(root / "IRMOF1_virtual_deletion_configuration.npz")
c = json.loads((root / "IRMOF1_voxel_model.json").read_text())
n = c["grid"]
M = n**3
b = c["cavity_probability"]
centres = np.vstack([z["before_A"][:, 1, :], z["trial_A"][1]]) % c["edge_A"]
v = np.floor(centres * n / c["edge_A"]).astype(int) % n
eligible = z["eligible"].reshape(-1)
grid = np.array(np.unravel_index(np.arange(M), (n, n, n))).T
radius = n * c["radius_A"] / c["edge_A"]
offset = grid.copy()
offset[offset > n // 2] -= n
offset = offset[np.sum(offset**2, axis=1) < radius**2]
idx = lambda x: np.ravel_multi_index(x.T, (n, n, n))
stencils = np.array([idx((w + offset) % n) for w in v])
coverage = np.bincount(stencils.ravel(), minlength=M)
actual = eligible & (coverage == 0)
print(
    "archive",
    actual.sum(),
    z["remaining"].sum(),
    "different voxels",
    np.sum(actual != z["remaining"].ravel()),
)
assert np.array_equal(actual, z["remaining"].ravel())
ref = list(csv.DictReader((root / "IRMOF1_virtual_deletions.csv").open()))


def density(free, open_here):
    return 1 - b + b * M * int(open_here) / free if free else 1.0


def save(name, rows):
    with (output / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


rng = np.random.default_rng(261226)
out = []
summary = []
for m in [1, 16, 32, 64, 96, 128, 142]:
    start = len(out)
    for rep in range(1 if m == 142 else 4):
        sel = (
            np.arange(m) if m == 142 else np.sort(rng.choice(len(v), m, replace=False))
        )
        cov = np.bincount(stencils[sel].ravel(), minlength=M)
        free = int(np.sum(eligible & (cov == 0)))
        for i in sel:
            j = idx(v[i])
            local = stencils[i]
            released = int(np.sum(eligible[local] & (cov[local] == 1)))
            found = bool(eligible[j] and cov[j] == 1)
            g = density(free + released, found)
            # Full-cell reference from distances to all remaining occupied voxels, without coverage counters.
            rest = v[sel[sel != i]]
            if len(rest):
                dist = cKDTree(rest, boxsize=n).query(
                    grid, k=1, distance_upper_bound=radius
                )[0]
                direct = eligible & (dist >= radius)
            else:
                direct = eligible.copy()
            rebuild = density(int(direct.sum()), direct[j])
            assert (
                free + released == direct.sum()
                and found == direct[j]
                and abs(g - rebuild) < 1e-12
            )
            if m == 142:
                assert abs(float(ref[i]["g_rebuilt"]) - g) < 1e-10
            stale = density(free, found)
            naive = density(free + released, True)
            out.append(
                dict(
                    N=m,
                    rep=rep,
                    i=i,
                    open_before=free,
                    released=released,
                    open_after=free + released,
                    centre_available=int(found),
                    g_local=g,
                    g_full=rebuild,
                    g_old_denominator=stale,
                    g_assume_open=naive,
                )
            )
    part = out[start:]
    summary.append(
        dict(
            N=m,
            tests=len(part),
            closed=sum(1 - r["centre_available"] for r in part),
            max_error=max(abs(r["g_local"] - r["g_full"]) for r in part),
            stale_max_pct=100
            * max(abs(r["g_old_denominator"] / r["g_full"] - 1.0) for r in part),
            assume_open_max_ratio=max(r["g_assume_open"] / r["g_full"] for r in part),
        )
    )
    print(summary[-1], flush=True)
save("deletions.csv", out)
save("summary.csv", summary)
