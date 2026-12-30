//! Optional FP64 pair evaluator. Built directly by rustc, with no crates.
//! Keep the layout and the reduction tree in sync with dense_lj.h.
#[repr(C)]
pub struct DenseBlock {
    x: [f64; 8],
    y: [f64; 8],
    z: [f64; 8],
    s2: [f64; 8],
    e4: [f64; 8],
    shift: [f64; 8],
}

// AArch64 Advanced SIMD operates on two FP64 distances per vector. Preserve
// the eight-lane tree and apply minimum images before the cell transform.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon<const PERIODIC: bool>(
    blocks: &[DenseBlock], p: [f64; 3], h: &[f64; 9], rc2: f64, skip: usize,
) -> f64 {
    use std::arch::aarch64::*;
    let mut sum = [vdupq_n_f64(0.0); 4];
    let zero = vdupq_n_f64(0.0);
    let one = vdupq_n_f64(1.0);
    let limit = vdupq_n_f64(rc2);
    for (j, b) in blocks.iter().enumerate() {
        for (lane, acc) in sum.iter_mut().enumerate() {
            let i = lane * 2;
            // Every array has eight initialized lanes, including padding.
            let load = |data: &[f64; 8]| unsafe { vld1q_f64(data.as_ptr().add(i)) };
            let mut x = vsubq_f64(vdupq_n_f64(p[0]), load(&b.x));
            let mut y = vsubq_f64(vdupq_n_f64(p[1]), load(&b.y));
            let mut z = vsubq_f64(vdupq_n_f64(p[2]), load(&b.z));
            if PERIODIC {
                let a = vsubq_f64(x, vrndnq_f64(x));
                let b = vsubq_f64(y, vrndnq_f64(y));
                let c = vsubq_f64(z, vrndnq_f64(z));
                let cart = |k: usize| {
                    let ab = vaddq_f64(vmulq_n_f64(a, h[k]), vmulq_n_f64(b, h[k+3]));
                    vaddq_f64(ab, vmulq_n_f64(c, h[k+6]))
                };
                x = cart(0);
                y = cart(1);
                z = cart(2);
            }
            let xy = vaddq_f64(vmulq_f64(x, x), vmulq_f64(y, y));
            let r2 = vaddq_f64(xy, vmulq_f64(z, z));
            let e4 = load(&b.e4);
            let mut mask = vandq_u64(vcltq_f64(r2, limit), vcgtq_f64(e4, zero));
            if PERIODIC {
                let index = (8*j + i) as u64;
                let ids = vsetq_lane_u64::<1>(index+1, vdupq_n_u64(index));
                mask = vbicq_u64(mask, vceqq_u64(ids, vdupq_n_u64(skip as u64)));
            }
            let t = vdivq_f64(load(&b.s2), vbslq_f64(mask, r2, one));
            let t3 = vmulq_f64(vmulq_f64(t, t), t);
            let lj = vmulq_f64(vmulq_f64(e4, t3), vsubq_f64(t3, one));
            let energy = vsubq_f64(lj, load(&b.shift));
            *acc = vaddq_f64(*acc, vbslq_f64(mask, energy, zero));
        }
    }
    (vaddvq_f64(sum[0])+vaddvq_f64(sum[1]))+(vaddvq_f64(sum[2])+vaddvq_f64(sum[3]))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn evaluate<const PERIODIC: bool>(
    blocks: &[DenseBlock], p: [f64; 3], h: &[f64; 9], rc2: f64, skip: usize,
) -> f64 {
    // The target guarantees NEON. Pointers used inside neon stay in each block.
    unsafe { neon::<PERIODIC>(blocks, p, h, rc2, skip) }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn evaluate<const PERIODIC: bool>(
    blocks: &[DenseBlock], p: [f64; 3], h: &[f64; 9], rc2: f64, skip: usize,
) -> f64 {
    let mut sum = [0.0; 8];
    for (j, b) in blocks.iter().enumerate() {
        for (i, acc) in sum.iter_mut().enumerate() {
            let mut x = p[0] - b.x[i];
            let mut y = p[1] - b.y[i];
            let mut z = p[2] - b.z[i];
            if PERIODIC {
                let a = x - x.round_ties_even();
                let b = y - y.round_ties_even();
                let c = z - z.round_ties_even();
                x = a * h[0] + b * h[3] + c * h[6];
                y = a * h[1] + b * h[4] + c * h[7];
                z = a * h[2] + b * h[5] + c * h[8];
            }
            let r2 = x * x + y * y + z * z;
            let active = (r2 < rc2) & (b.e4[i] > 0.0) & (!PERIODIC || j * 8 + i != skip);
            let t = b.s2[i] / if active { r2 } else { 1.0 };
            let t3 = t * t * t;
            let energy = b.e4[i] * t3 * (t3 - 1.0) - b.shift[i];
            *acc += if active { energy } else { 0.0 };
        }
    }
    ((sum[0] + sum[1]) + (sum[2] + sum[3])) + ((sum[4] + sum[5]) + (sum[6] + sum[7]))
}

/// # Safety
/// C++ supplies a live nonempty array of n initialized blocks and a cell of
/// nine doubles, immutable for this call. Both borrows end before returning.
#[no_mangle]
pub unsafe extern "C" fn poremc_dense_rust(
    blocks: *const DenseBlock, n: usize, x: f64, y: f64, z: f64, h: *const [f64; 9],
    rc2: f64, skip: usize, periodic: i32,
) -> f64 {
    let list = unsafe { std::slice::from_raw_parts(blocks, n) };
    let cell = unsafe { &*h };
    if periodic != 0 {
        evaluate::<true>(list, [x, y, z], cell, rc2, skip)
    } else {
        evaluate::<false>(list, [x, y, z], cell, rc2, skip)
    }
}
