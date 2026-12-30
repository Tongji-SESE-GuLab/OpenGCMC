# Benchmarks and numerical checks

Use the [CPU build](../README.md#run-a-mixture) and run commands from the repository root. Use a new destination for each simulation. The CSV files in this directory contain historical measurements. New runs write under `output/`.

## Eight-state separation screen

[Inputs](../examples/screen) · [Paired results](screen/pairs.csv) · [All timed segments](screen/segments.csv) · [Two confirming windows per state and engine](screen/windows.csv)

Co(TPT)(TATBA) at 298.15 K, 0.1 and 1 bar. The four feeds are CO₂/N₂ (15/85), CO₂/CH₄ (40/60), C₂H₆/C₂H₄ (50/50) and SF₆/N₂ (10/90). Both engines used the 552-site charged CIF, Lorentz–Berthelot mixing, shifted Lennard–Jones interactions at 12 Å, direct Ewald (α = 0.265 Å⁻¹, maximum index 7) and the same Peng–Robinson fugacities.

```bash
python benchmarks/screen/verify.py
python benchmarks/screen/replay.py --output output/screen
python benchmarks/screen/verify.py --replay output/screen
```

The first command reconstructs the paired comparison. The second reruns OpenGCMC with the [automatic defaults](../agent.md), the original seeds and the archived window lengths. The last recomputes statistics from the new count arrays, checks the CSV summaries and tests equivalence against the archived RASPA3 results. For a single replay, append `--case co2n2_1bar` to both the second and third commands.

**Default selection.** The [paired pilot](screen/pilot.csv) compares a 32³ Boltzmann field with whole-molecule proposals against a 64³ field with linear interpolation in steep regions and joint guidance for eligible species. Four chains per state used the same starting coordinates, seeds, move weights, ten trials and 2,400 cycles per chain. The table gives minimum ESS and maximum R̂ across the six states containing guest partial charges. The timed comparison below uses separate production windows.

**Timing.** The engines alternated segments on one Intel Xeon Platinum 8255C core. The build records identify OpenGCMC 1.0.0 (`d971412+dense`, portable GCC 8.5, OpenMP off) and RASPA3 3.1.0 (`a4b60a0aad` with local changes). OpenGCMC used the settings later made automatic in `a45804a`. The 212 process times include initialization, earlier windows and confirmation. OpenGCMC used 96 segments and 54.40 million attempts. RASPA3 used 116 segments and 108.84 million attempts. The **5.92×** ratio divides summed RASPA3 time by summed OpenGCMC time. The **3.89×** median weights each of the eight ratios equally.

**Sampling.** Each state starts four chains with 2,500 initialization cycles. Two use the target fugacities, one reduces B to 1% and one reduces A to 1% during initialization. Production starts at 20,000 cycles per chain and doubles the window length after a failed check. The number of attempts per cycle is `2 × max(20, initial molecule count in this segment)`. The replay fixes the OpenGCMC budget to the two successful 20,000-cycle windows for each state.

**Precision.** Each of two consecutive disjoint windows must meet all of the following criteria.

- Maximum rank-normalized split R̂ ≤ 1.01 and minimum effective sample size (ESS) ≥ 400 over both component counts, total count and the linearized log-selectivity fluctuation.
- A 95% half-width ≤ 0.05 mmol/g for each loading and a multiplicative 95% half-width ≤ 1.15 for selectivity. The critical value is the 97.5th percentile of Student’s t distribution with three degrees of freedom.
- Between halves, loading shifts ≤ 0.10 mmol/g and selectivity changes within a factor of 1.25. Between windows, the same bounds apply together with a limit of three combined standard errors on the loading and log-selectivity scales.

**Equivalence.** The final windows provide the estimates. The complete 95% intervals for the two loading differences must lie within ±0.10 mmol/g. The complete 95% interval for the OpenGCMC/RASPA3 selectivity ratio must lie within 0.80–1.25. Standard errors from the two engines combine in quadrature.

## Dilute pores and flexible guests

```bash
mkdir -p output
python tools/benchmark_two_pore.py output/two-pore.json
python benchmarks/mfi/benchmark.py --output output/mfi
python benchmarks/mfi/analyze.py output/mfi
```

The two-pore control enumerates 16 occupancy and conformer states. The MFI test uses equimolar CO₂/CH₄ at 298 K and 0.2 bar with all six execution orders, one common seed per order. The two field methods use a fixed 32³ grid, four trials and a 0.75 root bias. Each chain discards 32,000 attempts and records every twentieth attempt for 320,000 production attempts.

| [Archived ARM64 run](mfi/archive.csv), revision `6c4af7a` | Total-count ESS/s in production | Time to joint precision |
|---|---:|---:|
| Direct | 34.27 | 24.17 s |
| Single-stage correction | 139.47 | 3.36 s |
| Delayed acceptance | 499.51 | 3.61 s |

Time to precision includes setup and warm-up through two successive passing cumulative checkpoints. The Monte Carlo standard error must be ≤ 0.20 for each count and ≤ 0.10 for log selectivity, with R̂ < 1.01 and ESS ≥ 400 for all three. The [TON inputs](../examples/ton) compare whole-chain and suffix regrowth of n-butane at 298.15 K and 2 Pa fugacity.

### MFI activity exchange and dispatch

```bash
python tools/benchmark_activity_exchange.py benchmarks/mfi/mfi_source.json --cache output/fields --output output/exchange.json --energy-audit
python -m pip install -e '.[mcp]'
python benchmarks/mfi/dispatch.py --output output/dispatch
```

The exchange calculation uses eight ladders across 11 pressures from 0.025 to 5 bar, with 100 warm-up rounds, 900 production rounds and 1,200 attempts per round. The endpoint check rebuilds the full signed Ewald sum for each of the 88 configurations. The dispatch test submits the same request twice over MCP stdio and checks that 12 chains complete 24 blocks under one run ID. At this budget, the archived precision flags are true at 0.2 bar and false at 1 and 5 bar.

## Crowded pores

```bash
python benchmarks/dense/footprint.py --output output/deletions
python benchmarks/dense/capture.py --output output/dense
python benchmarks/dense/reduce.py --raw output/dense --output output/energy
python benchmarks/dense/methane.py --rerun output/methane.csv
```

- **Reverse insertion density.** Compare the local voxel update with full periodic reconstruction for 1,490 virtual deletions across seven occupancies.
- **Dense-Ewald.** Reconstruct energies and reciprocal amplitudes independently for 109 configurations of a 25/75 CO₂/CH₄ mixture in IRMOF-1 at 323 K and 100 bar. The reference maximum absolute difference in energy divided by kB is 6.34 × 10⁻⁹ K.
- **Methane exchange.** In IRMOF-1 at 298 K and 100 bar, increasing the cavity probability from 0 to 0.95 raised insertion acceptance from 4.31% to 35.16% and reduced mean attempts per effective count sample from 9,410 to 1,347. Run `python benchmarks/dense/methane.py` to summarize the [eight archived chains](dense/methane.csv).

## CUDA replicas

With a CUDA toolkit, cuFFT and an NVIDIA GPU, build for the target architecture. The commands use `sm_86` for the RTX 3070 Ti Laptop GPU.

```bash
python native/build.py --portable --no-openmp --cuda --cuda-arch sm_86
POREMC_TEST_CUDA=1 python -m pytest -q tests/test_dense_cuda.py
python benchmarks/dense/batch.py --chains 24 --output output/gpu24
python benchmarks/dense/batch.py --chains 96 --output output/gpu96
```

The [GPU comparison](dense/gpu.csv) uses CO₂ in IRMOF-1 at 323 K and 100 bar. Each clock includes setup, warm-up, production, trajectory output and final energy checks against an independent CPU sampler.

| Execution | Production attempts per chain | Save every | Wall time | Loading ESS/s |
|---|---:|---:|---:|---:|
| 24 GPU streams | 4,800,000 | 50 | 1,579.80 s | 2.73 |
| 24 GPU chains batched | 4,800,000 | 50 | 190.84 s | 22.60 |
| 8 CPU chains on Core i7-12700H | 3,200,000 | 500 | 34.49 s | 36.81 |
| 96 GPU chains batched | 3,200,000 | 500 | 250.60 s | 68.03 |

Batching 24 chains increased throughput **8.28×** with identical molecule counts across 2,304,000 observations. The 96-chain comparison uses aggregate ESS per wall second across different numbers of concurrent chains.
