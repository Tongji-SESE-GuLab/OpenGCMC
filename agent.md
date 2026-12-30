# Run OpenGCMC with the validated defaults

Start in the repository root. Use `opengcmc validate` and `opengcmc run` for a single state. Use the [four-chain replay](#4-confirm-precision) for the paper’s separation screen and [automatic scheduling](#5-run-an-isotherm-with-automatic-scheduling) for pressure sweeps.

## 1. Prepare the CPU engine

In a fresh checkout, use Python ≥3.10 with a C++17 compiler. Activate the same environment for every command.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python native/build.py --portable --no-openmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Reuse the installed environment and library on later runs. Set `CXX` before building to select a compiler. For timings, record the CPU, compiler, software revision, thread count and whether the host fields were already prepared.

## 2. Supply the model and let OpenGCMC choose the sampler

Start with [CO₂/N₂ at 1 bar](examples/screen/co2n2_1bar.json). To change the model, copy the JSON, [CIF](examples/screen/Co_TPT_TATBA.cif) and [force field](examples/screen/framework.json) together. File paths are relative to the input JSON.

- Set `temperature_K` and total `reservoir.pressure_Pa`. Use `10000` for 0.1 bar and `100000` for 1 bar. Give `mole_fractions` and `fugacity_coefficients` in `species` order. For each component, fugacity is pressure × mole fraction × fugacity coefficient. Recalculate the coefficients when the state changes.
- Use Å for coordinates and `sigma`, kelvin for the Lennard–Jones well depth `epsilon` (ε/kB), elementary charges for `charge` and g/mol for `molar_mass`. The example uses all 552 CIF site charges and a 12 Å cutoff. Keep the electrostatic model and force field associated with the structure.
- Set the seed, burn-in attempts, production attempts and sampling interval in `sampling`. Keep the example’s move weights for the paper protocol. `host_field_cache` points to a writable directory for reuse across compatible runs.
- Leave `driver`, `sampling_mode`, `trials`, `grid_root_bias`, `host_grid_mesh`, `host_grid_steep` and `rigid_proposal` unset. For a new fixed-host, native classical CPU calculation with rigid, net-neutral guests, the policy reads the explicit total pressure. Fugacity-only and activity-only inputs carry their own sampling settings.

At **0 < P ≤ 1 bar**, look for `driver = cpp`, `sampling_mode = delayed`, `trials` filled with 10 and `grid_root_bias = 0.6`. The [selection code](poremc/low_pressure.py) distinguishes two guest models.

| Guest sites | `host_grid_mesh` | `host_grid_steep` | `rigid_proposal` | Example |
|---|---|---|---|---|
| At least one partial charge, direct Ewald | `[64,64,64]` | `linear` | `host-pose` | [SF₆/N₂](examples/screen/sf6_n2_1bar.json) |
| All charges zero | `[32,32,32]` | `boltzmann` | `whole` | [C₂H₆/C₂H₄](examples/screen/c2h6_c2h4_1bar.json) |

`guided_species` lists the molecules that use joint position and orientation proposals. Expect both CO₂ and N₂ for CO₂/N₂, CO₂ for CO₂/CH₄, and N₂ for SF₆/N₂. A configured grid or guide with explicit delayed sampling can pin a tuned protocol. Check the resolved settings before collecting data.

## 3. Validate, run and inspect

Choose a fresh output directory for each calculation. The first validation can build the reusable fields in `examples/screen/.poremc_cache/`.

```bash
mkdir -p output
opengcmc validate examples/screen/co2n2_1bar.json > output/validated.json
opengcmc run examples/screen/co2n2_1bar.json -o output/co2n2
python - <<'PY'
import json
from pathlib import Path
check = json.loads(Path("output/validated.json").read_text())
result = json.loads(Path("output/co2n2/result.json").read_text())
settings = result["metadata"]["sampling"]
assert check["valid"] and check["host_atoms"] == 552
assert settings == check["sampling"]
assert settings["driver"] == "cpp" and settings["sampling_mode"] == "delayed"
assert settings["guided_species"] == ["CO2", "N2"]
assert settings["host_grid_mesh"] == [64, 64, 64] and settings["host_grid_steep"] == "linear"
assert settings["grid_root_bias"] == 0.6 and all(k == 10 for row in settings["trials"] for k in row)
print(settings, result["uptake_mmol_g"], result["species_statistics"])
PY
```

The example produces a short trajectory. `species_statistics` reports molecule counts, `uptake_mmol_g` gives loadings, and `counts` holds the ordered samples. Preserve the source files, seed, `input.json`, `result.json`, `checkpoint.json` and `final.xyz`.

For another production segment, use the same model and reservoir. The checkpoint restores the random stream and sampler. The CLI skips burn-in on restart.

```bash
opengcmc run examples/screen/co2n2_1bar.json \
  --restart output/co2n2/checkpoint.json -o output/continued
```

## 4. Confirm precision

For the eight-state benchmark, use a fresh output path. Add `--case co2n2_1bar` to both commands to check just that state. The script uses the archived segment seeds, four chains and two disjoint production windows. It saves the count traces and reports each window in a CSV.

```bash
python benchmarks/screen/replay.py --output output/screen
python benchmarks/screen/verify.py --replay output/screen
```

Require `confirmed=True` on the second window. Report both loadings, selectivity `S = (qA/qB)/(yA/yB)`, uncertainties, maximum rank-normalized split R̂, minimum effective sample size (ESS) and the timing definition. Apply the [precision and equivalence criteria](benchmarks/README.md#eight-state-separation-screen) to the appropriate observables.

For a new state, the local controller can run four independent chains and collect their diagnostics. Change the key for a new calculation. Repeating an identical submission with the same key retrieves the original run.

```bash
mkdir -p output
opengcmc-mcp --root output/controller submit examples/screen/co2_ch4_0p1bar.json \
  --seed 183611 --key screen-demo --replicas 4 \
  --count-mcse 0.20 --log-selectivity-mcse 0.10 > output/submission.json
run_id=$(python -c 'import json; print(json.load(open("output/submission.json"))["run_id"])')
opengcmc-mcp --root output/controller work "$run_id" --workers 2
opengcmc-mcp --root output/controller result "$run_id" > output/results.json
```

Inspect `sampling_policy.points`, then `points[].counts_per_cell`, `uptake_ci95_mmol_g` and `selectivity`. Here `precision_met` checks the two standard-error targets and R̂ < 1.01. A null value means no target was requested. Check ESS separately. If the uncertainties exceed the requested targets, increase the production budget and record the additional work. For an MCP client, install `python -m pip install -e '.[mcp]'` and use [the stdio example](benchmarks/mfi/dispatch.py).

## 5. Run an isotherm with automatic scheduling

Use the scheduler CLI for a series of pressures. Its default is `--sampling-policy auto`. Start from the [native CPU input](examples/dense/IRMOF-1_CO2_schedule.json) and supply one [reservoir per pressure](examples/dense/IRMOF-1_CO2_reservoirs.json). Keep `sampling.driver` set to `cpp` for Dense screening. The example sets the starting sampler to `delayed` and leaves the mesh, proposal and block length for the scheduler to select. The local controller runs with the base installation.

```bash
mkdir -p output
opengcmc-mcp --root output/sweep submit examples/dense/IRMOF-1_CO2_schedule.json \
  --reservoirs-json examples/dense/IRMOF-1_CO2_reservoirs.json \
  --seed 62218 --key irmof-co2 --replicas 4 > output/sweep-plan.json
run_id=$(python -c 'import json; print(json.load(open("output/sweep-plan.json"))["run_id"])')
opengcmc-mcp --root output/sweep work "$run_id" --workers 4
opengcmc-mcp --root output/sweep result "$run_id" > output/sweep-results.json
python - <<'PY'
import json
from pathlib import Path
run = json.loads(Path("output/sweep-results.json").read_text())
assert run["status"] == "completed" and not run["errors"]
for point in run["points"]:
    decision = point["sampling_decision"]
    stats = point["counts_per_cell"]["CO2"]
    print(point["reservoir"]["pressure_Pa"] / 1e5, "bar", decision["selected"],
          decision["reason"], point["uptake_mmol_g"], stats["rank_split_rhat"], stats["ess"])
PY
```

On an Apple M5, all 12 chains completed. The scheduler chose `delayed` at 1 bar and `dense-ewald` at 35 and 100 bar. Read `sampling_policy.points` in the plan for the selections on your machine. The path in `sampling_policy.report` is relative to `output/sweep/`.

Check the achieved precision after each fixed budget. At 35 bar the count ESS was 383 after 3.2 million production attempts per chain. A separate continuation from the four checkpoints brought it to 685 after 6.4 million attempts per chain (R̂ = 1.0034).

The [policy](poremc/sampling_policy.py) first resolves the low-pressure defaults. For eligible single-component jobs with at least one million planned production attempts per state across the replicas, it screens activity, cell volume and initial loading. Pilot runs compare the input sampler with Dense or Dense-Ewald. The switch requires consistent mean loadings and projected gains of at least 1.5× in attempt and effective sampling rates including pilot cost. The scheduler freezes its choice before production. Use `--sampling-policy input` to reproduce a specified sampler at every point.
