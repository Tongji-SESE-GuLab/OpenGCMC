#pragma once
#include <stdint.h>
#include <stddef.h>

// Borrowed host arrays for one complete trajectory. The plugin copies immutable
// tables on first use. No callbacks or pointers into host state in the MC loop.
struct DenseMode { double k[3], weight; int h[3]; };
struct DenseOffset { int xy; uint32_t bits; };
struct DenseCounters {
    uint64_t launches, synchronizations, uploaded, downloaded, attempts, accepted;
    uint64_t exact, reciprocal, cached_reads, grid_sites, rebases, replicas, reused;
};
struct DenseJob {
    size_t atoms, grid, modes, offset_count;
    uint64_t seed, first, burn, steps, every, n, capacity;
    double temperature, bias, log_zv, translation, rotation, probability[5];
    double energy, background, host_charge, host_reciprocal, internal, reference, self, charge;
    const double *sigma, *epsilon, *q, *body;
    const double *host_sigma, *host_sqrt_e, *host_q;
    const DenseMode* modes_in;
    const DenseOffset* offsets;
    const uint32_t* eligible;
    double *xyz, *spectrum;
    uint64_t *counts, *moves, *stages;
    double *energies, *timing;
    int available;
    DenseCounters counters;
};
extern "C" {
int poremc_pair_cuda_dense_v2(void* const*,DenseJob*,size_t);
int poremc_short_cuda_dense(void* const*,DenseJob*,size_t);
int poremc_dense_device_v1(int,char*,size_t);
}
