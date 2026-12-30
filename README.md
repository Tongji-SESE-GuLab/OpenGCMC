# OpenGCMC

**Locality-resolved grand canonical Monte Carlo (LR-GCMC) for adsorption in porous materials.**

OpenGCMC samples molecular populations in a fixed framework. At low loading, reusable Lennard–Jones and electrostatic fields guide trial positions and orientations. Single-stage or delayed acceptance corrects the trials against the target potential. At high loading, Dense and Dense-Ewald recover the reverse insertion probability from the departing molecule’s footprint. Dense-Ewald updates reciprocal structure factors on acceptance.

[Default sampler](agent.md) · [Automatic scheduling](agent.md#5-run-an-isotherm-with-automatic-scheduling) · [Benchmark protocols and data](benchmarks/README.md) · [Input examples](examples) · [MIT license](LICENSE)

## Run a mixture

Use Python 3.10 or later and a C++17 compiler on Linux or macOS. From the repository root, build the CPU library in the editable installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python native/build.py --portable --no-openmp

opengcmc validate examples/screen/co2n2_1bar.json
opengcmc run examples/screen/co2n2_1bar.json -o output/co2n2
```

This example samples a 15/85 CO₂/N₂ feed in Co(TPT)(TATBA) at 298.15 K and 1 bar. After 4,000 warm-up attempts it records 500 count pairs over 20,000 production attempts. Open `output/co2n2/result.json` for `uptake_mmol_g`, `species_statistics` and `metadata.sampling`. The same directory contains the input, a restart checkpoint and the final guest coordinates.

## Low-pressure defaults

For a new classical CPU run with a fixed host and rigid, net-neutral molecules, supply the total pressure in `reservoir.pressure_Pa`. At **0 < P ≤ 100,000 Pa** the [default policy](poremc/low_pressure.py) uses the C++ sampler, delayed acceptance, **10 trials** and a **0.6 root bias**. Leave sampler settings unset as in the [eight input files](examples/screen).

| Guest model | Host field | Steep regions | Rigid proposal |
|---|---:|---|---|
| Partial site charges with direct Ewald | 64³ | Linear | `host-pose` for eligible linear molecules |
| All guest site charges zero | 32³ | Boltzmann | `whole` |

A [paired pilot](benchmarks/screen/pilot.csv) explains the choice for partially charged guests. For CO₂/N₂ at 1 bar, switching from 32³ whole-molecule proposals to the 64³ linear field with joint pose guidance raised the minimum ESS from 10.3 to 1,877.8 at the same sampling budget.

## Automatic scheduling

For a pressure sweep, use [`opengcmc-mcp submit`](agent.md#5-run-an-isotherm-with-automatic-scheduling) with the default `--sampling-policy auto`. The scheduler selects a sampler at each pressure before production. For eligible single-component runs with a `cpp` driver, it compares the input sampler with Dense for single-site Lennard–Jones guests or Dense-Ewald for rigid molecules with partial charges. A switch requires agreement between pilot loadings and projected gains of at least 1.5× in both attempt rate and effective sampling rate, including pilot cost. Restarts keep the selected sampler.

In a four-chain test of [CO₂ in IRMOF-1](examples/dense/IRMOF-1_CO2_schedule.json) at 323 K on an Apple M5, the scheduler selected `delayed` at 1 bar and `dense-ewald` at 35 and 100 bar. Use the [pressure-specific fugacity coefficients](examples/dense/IRMOF-1_CO2_reservoirs.json) and inspect `sampling_policy.points` for the decision and reason at each pressure.

## Performance at matched precision

The archived single-core benchmark used four feeds at both 0.1 and 1 bar in Co(TPT)(TATBA). Each engine ran four chains per state until two consecutive production windows passed the loading and selectivity criteria. The table sums simulation-process wall times from initialization through confirmation on an Intel Xeon Platinum 8255C.

| Eight matched states | OpenGCMC delayed | RASPA3 3.1.0 | RASPA3 time / OpenGCMC time |
|---|---:|---:|---:|
| Cumulative time | 2,055.07 s | 12,166.09 s | **5.92×** |

Across the [eight pairs](benchmarks/screen/pairs.csv), the median time ratio was **3.89×**. All eight passed the equivalence tests for both component loadings and selectivity. The historical run specified the optimized protocol explicitly. This version selects it automatically.

```bash
# Recompute the archived comparison from segment and window records.
python benchmarks/screen/verify.py
# Run four OpenGCMC chains for each of the eight states.
python benchmarks/screen/replay.py --output output/screen
python benchmarks/screen/verify.py --replay output/screen
```

## Other calculations

| Calculation | Entry point |
|---|---|
| Direct, single-stage and delayed sampling in MFI | [Six-seed comparison](benchmarks/mfi/benchmark.py) |
| Flexible n-butane in TON | [Whole chain](examples/ton/ton_butane_dilute.json) · [Suffix regrowth](examples/ton/ton_butane_dilute_suffix.json) |
| IRMOF-1 at 100 bar | [CH₄ Dense](examples/dense/IRMOF-1_CH4.json) · [CO₂ Dense-Ewald](examples/dense/IRMOF-1_CO2_Ewald.json) · [CUDA replicas](benchmarks/dense/batch.py) |
| Pressure sweeps and independent chains | [Sampler selection](poremc/sampling_policy.py) · [Local and Slurm execution](poremc/scheduling.py) · [MCP](poremc/mcp.py) |
| Periodic machine-learned interactions | [Energy interface](poremc/atomistic_mlp.py) |
| Constant-potential calculations | [Electrode response](poremc/electrode.py) · [Fixed-coordinate charge changes](poremc/reaction_cache.py) |

Run `python -m pytest -q` for the regression suite. See the [benchmark guide](benchmarks/README.md) for CUDA builds, energy checks and timing definitions.
