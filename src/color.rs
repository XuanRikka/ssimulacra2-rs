use fearless_simd::{Select, Simd, SimdBase, SimdFloat};
use fearless_simd_macros::simd;

const M: [f32; 9] = [
    0.30,
    1.0 - 0.078 - 0.30,
    0.078,
    0.23,
    1.0 - 0.078 - 0.23,
    0.078,
    0.24342268924547819,
    0.20476744424496821,
    1.0 - 0.24342268924547819 - 0.20476744424496821,
];

const B0: f32 = 0.0037930732552754493;

pub struct PremulAbsorb {
    pub m: [f32; 9],
    pub neg_bias_cbrt: [f32; 3],
}

pub fn premul_absorb(intensity_target: f32) -> PremulAbsorb {
    let mut m = [0.0f32; 9];
    for i in 0..9 {
        m[i] = M[i] * (intensity_target / 255.0);
    }
    let nb = -B0.cbrt();
    PremulAbsorb {
        m,
        neg_bias_cbrt: [nb, nb, nb],
    }
}

fn eval_rational_poly(x: f32, p: &[f32; 5], q: &[f32; 5]) -> f32 {
    let mut yp = p[4];
    let mut yq = q[4];
    for i in (0..4).rev() {
        yp = yp.mul_add(x, p[i]);
        yq = yq.mul_add(x, q[i]);
    }
    yp / yq
}

const SRGB_P: [f32; 5] = [
    2.200248328e-04,
    1.043637593e-02,
    1.624820318e-01,
    7.961564959e-01,
    8.210152774e-01,
];
const SRGB_Q: [f32; 5] = [
    2.631846970e-01,
    1.076976492e+00,
    4.987528350e-01,
    -5.512498495e-02,
    6.521209011e-03,
];

pub fn srgb_to_linear(x: f32) -> f32 {
    let sign = x.to_bits() & 0x8000_0000;
    let a = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    let linear = a * (1.0 / 12.92);
    let poly = eval_rational_poly(a, &SRGB_P, &SRGB_Q);
    let mag = if a > 0.04045 { poly } else { linear };
    f32::from_bits(mag.to_bits() | sign)
}

const K_EXP_BIAS: i32 = 0x5480_0000u32 as i32;
const K_EXP_MUL: i32 = 0x002A_AAAA;
const K1_3: f32 = 1.0 / 3.0;
const K4_3: f32 = 4.0 / 3.0;

fn cube_root_and_add(x: f32, add: f32) -> f32 {
    let xa = x;
    let xa3 = K1_3 * xa;

    let m1 = xa.to_bits() as i32;
    let m2 = if m1 == 0 {
        0
    } else {
        K_EXP_BIAS.wrapping_sub((m1 >> 23).wrapping_mul(K_EXP_MUL))
    };
    let mut r = f32::from_bits(m2 as u32);

    for _ in 0..3 {
        let r2 = r * r;
        r = (-xa3).mul_add(r2 * r2, K4_3 * r);
    }
    let r2 = r * r;
    let t = (-xa).mul_add(r2 * r2, r);
    r = K1_3.mul_add(t, r);
    let r2 = r * r;
    r2.mul_add(x, add)
}

#[simd]
fn cube_root_and_add_simd<S: Simd>(simd: S, x: S::f32s, add: S::f32s) -> S::f32s
{
    let k1_3_s = S::f32s::splat(simd, K1_3);
    let xa = x;
    let xa3 = k1_3_s * xa;

    let m1 = xa.to_bits();
    let sub = S::u32s::splat(simd, K_EXP_BIAS as u32) - (m1 >> 23u32)
        * S::u32s::splat(simd, K_EXP_MUL as u32);
    let zero = S::u32s::splat(simd, 0);
    let cond = m1.simd_eq(zero);
    let m2 = cond.select(zero, sub);
    let mut r = S::f32s::from_bits(m2);

    let k4_3_s = S::f32s::splat(simd, K4_3);
    for _ in 0..3 {
        let r2 = r * r;
        r = (-xa3).mul_add(r2 * r2, k4_3_s * r);
    }
    let r2 = r * r;
    let t = (-xa).mul_add(r2 * r2, r);
    r = k1_3_s.mul_add(t, r);
    let r2 = r * r;
    r2.mul_add(x, add)
}

pub fn to_xyb(r: f32, g: f32, b: f32, pa: &PremulAbsorb) -> (f32, f32, f32) {
    let mixed0 = pa.m[0].mul_add(r, pa.m[1].mul_add(g, pa.m[2].mul_add(b, B0)));
    let mixed1 = pa.m[3].mul_add(r, pa.m[4].mul_add(g, pa.m[5].mul_add(b, B0)));
    let mixed2 = pa.m[6].mul_add(r, pa.m[7].mul_add(g, pa.m[8].mul_add(b, B0)));
    let l0 = cube_root_and_add(mixed0.max(0.0), pa.neg_bias_cbrt[0]);
    let l1 = cube_root_and_add(mixed1.max(0.0), pa.neg_bias_cbrt[1]);
    let l2 = cube_root_and_add(mixed2.max(0.0), pa.neg_bias_cbrt[2]);
    let x = 0.5 * (l0 - l1);
    let y = 0.5 * (l0 + l1);
    let z = l2;
    (x, y, z)
}

#[simd]
pub fn to_xyb_simd<S: Simd>(simd: S, r: S::f32s, g: S::f32s, b: S::f32s, pa: &PremulAbsorb)
    -> (S::f32s, S::f32s, S::f32s)
{
    let mixed0 = S::f32s::splat(simd, pa.m[0])
        .mul_add(r, S::f32s::splat(simd, pa.m[1])
            .mul_add(g, S::f32s::splat(simd, pa.m[2])
                .mul_add(b, S::f32s::splat(simd, B0))));
    let mixed1 = S::f32s::splat(simd, pa.m[3])
        .mul_add(r, S::f32s::splat(simd, pa.m[4])
            .mul_add(g, S::f32s::splat(simd, pa.m[5])
                .mul_add(b, S::f32s::splat(simd, B0))));
    let mixed2 = S::f32s::splat(simd, pa.m[6])
        .mul_add(r, S::f32s::splat(simd, pa.m[7])
            .mul_add(g, S::f32s::splat(simd, pa.m[8])
                .mul_add(b, S::f32s::splat(simd, B0))));

    let zero = S::f32s::splat(simd, 0.0);
    let l0 = cube_root_and_add_simd(simd, mixed0.max(zero),
                                    S::f32s::splat(simd, pa.neg_bias_cbrt[0]));
    let l1 = cube_root_and_add_simd(simd, mixed1.max(zero),
                                    S::f32s::splat(simd, pa.neg_bias_cbrt[1]));
    let l2 = cube_root_and_add_simd(simd, mixed2.max(zero),
                                    S::f32s::splat(simd, pa.neg_bias_cbrt[2]));

    let t = S::f32s::splat(simd, 0.5);
    let x = t * (l0 - l1);
    let y = t* (l0 + l1);
    let z = l2;
    (x, y, z)
}

pub fn make_positive_xyb(x: f32, y: f32, b: f32) -> (f32, f32, f32) {
    (x * 14.0 + 0.42, y + 0.01, (b - y) + 0.55)
}

#[simd]
pub fn make_positive_xyb_simd<S: Simd>(simd: S, x: S::f32s, y: S::f32s, b: S::f32s)
    -> (S::f32s, S::f32s, S::f32s)
{
    (
        x * S::f32s::splat(simd, 14.0) + S::f32s::splat(simd, 0.42),
        y + S::f32s::splat(simd, 0.01),
        (b - y) + S::f32s::splat(simd, 0.55),
    )
}
