use crate::image::Plane;

#[derive(Clone)]
pub struct RecursiveGaussian {
    pub n2: [f32; 12],
    pub d1: [f32; 12],
    pub mul_prev: [f32; 12],
    pub mul_prev2: [f32; 12],
    pub mul_in: [f32; 12],
    pub radius: usize,
}

pub fn create_recursive_gaussian(sigma: f64) -> RecursiveGaussian {
    const K_PI: f64 = std::f64::consts::PI;
    let radius = (3.2795 * sigma + 0.2546) as f32;
    let radius = radius.round() as f64;

    let pi_div_2r = K_PI / (2.0 * radius);
    let omega = [pi_div_2r, 3.0 * pi_div_2r, 5.0 * pi_div_2r];

    let p_1 = 1.0 / (0.5 * omega[0]).tan();
    let p_3 = -1.0 / (0.5 * omega[1]).tan();
    let p_5 = 1.0 / (0.5 * omega[2]).tan();
    let r_1 = p_1 * p_1 / omega[0].sin();
    let r_3 = -p_3 * p_3 / omega[1].sin();
    let r_5 = p_5 * p_5 / omega[2].sin();

    let neg_half_sigma2 = -0.5 * sigma * sigma;
    let recip_radius = 1.0 / radius;
    let rho = [
        (neg_half_sigma2 * omega[0] * omega[0]).exp() * recip_radius,
        (neg_half_sigma2 * omega[1] * omega[1]).exp() * recip_radius,
        (neg_half_sigma2 * omega[2] * omega[2]).exp() * recip_radius,
    ];

    let d_13 = p_1 * r_3 - r_1 * p_3;
    let d_35 = p_3 * r_5 - r_3 * p_5;
    let d_51 = p_5 * r_1 - r_5 * p_1;
    let recip_d13 = 1.0 / d_13;
    let zeta_15 = d_35 * recip_d13;
    let zeta_35 = d_51 * recip_d13;

    let mut a = [p_1, p_3, p_5, r_1, r_3, r_5, zeta_15, zeta_35, 1.0];
    inv3x3_matrix(&mut a);
    let gamma = [1.0, radius * radius - sigma * sigma, zeta_15 * rho[0] + zeta_35 * rho[1] + rho[2]];
    let beta = mat_mul3(&a, &gamma);

    let mut rg = RecursiveGaussian {
        n2: [0.0; 12],
        d1: [0.0; 12],
        mul_prev: [0.0; 12],
        mul_prev2: [0.0; 12],
        mul_in: [0.0; 12],
        radius: radius as usize,
    };

    for i in 0..3 {
        let n2 = -beta[i] * (omega[i] * (radius + 1.0)).cos();
        let d1 = -2.0 * (omega[i]).cos();
        for lane in 0..4 {
            rg.n2[4 * i + lane] = n2 as f32;
            rg.d1[4 * i + lane] = d1 as f32;
        }
        let d_2 = d1 * d1;
        rg.mul_prev[4 * i + 0] = (-d1) as f32;
        rg.mul_prev[4 * i + 1] = (d_2 - 1.0) as f32;
        rg.mul_prev[4 * i + 2] = (-d_2 * d1 + 2.0 * d1) as f32;
        rg.mul_prev[4 * i + 3] = (d_2 * d_2 - 3.0 * d_2 + 1.0) as f32;
        rg.mul_prev2[4 * i + 0] = -1.0;
        rg.mul_prev2[4 * i + 1] = d1 as f32;
        rg.mul_prev2[4 * i + 2] = (-d_2 + 1.0) as f32;
        rg.mul_prev2[4 * i + 3] = (d_2 * d1 - 2.0 * d1) as f32;
        rg.mul_in[4 * i + 0] = n2 as f32;
        rg.mul_in[4 * i + 1] = (-d1 * n2) as f32;
        rg.mul_in[4 * i + 2] = (d_2 * n2 - n2) as f32;
        rg.mul_in[4 * i + 3] = (-d_2 * d1 * n2 + 2.0 * d1 * n2) as f32;
    }
    rg
}

fn inv3x3_matrix(a: &mut [f64; 9]) -> bool {
    let t = [
        a[4] * a[8] - a[5] * a[7],
        a[2] * a[7] - a[1] * a[8],
        a[1] * a[5] - a[2] * a[4],
        a[5] * a[6] - a[3] * a[8],
        a[0] * a[8] - a[2] * a[6],
        a[2] * a[3] - a[0] * a[5],
        a[3] * a[7] - a[4] * a[6],
        a[1] * a[6] - a[0] * a[7],
        a[0] * a[4] - a[1] * a[3],
    ];
    let det = a[0] * t[0] + a[1] * t[3] + a[2] * t[6];
    if det.abs() < 1e-10 {
        return false;
    }
    let idet = 1.0 / det;
    for i in 0..9 {
        a[i] = t[i] * idet;
    }
    true
}

fn mat_mul3(a: &[f64; 9], b: &[f64; 3]) -> [f64; 3] {
    [
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
        a[3] * b[0] + a[4] * b[1] + a[5] * b[2],
        a[6] * b[0] + a[7] * b[1] + a[8] * b[2],
    ]
}

pub fn fast_gaussian1d(rg: &RecursiveGaussian, input: &[f32], width: usize, out: &mut [f32]) {
    let n_radius = rg.radius as isize;
    let n2 = [rg.n2[0], rg.n2[4], rg.n2[8]];
    let d1 = [rg.d1[0], rg.d1[4], rg.d1[8]];

    let mut y1 = [0.0f32; 3];
    let mut y2 = [0.0f32; 3];

    for n in -n_radius + 1..width as isize {
        let left = n - n_radius - 1;
        let right = n + n_radius - 1;
        let l = if left >= 0 { input[left as usize] } else { 0.0 };
        let r = if right < width as isize { input[right as usize] } else { 0.0 };
        let s = l + r;

        let o0 = n2[0].mul_add(s, (-d1[0]).mul_add(y1[0], -y2[0]));
        let o1 = n2[1].mul_add(s, (-d1[1]).mul_add(y1[1], -y2[1]));
        let o2 = n2[2].mul_add(s, (-d1[2]).mul_add(y1[2], -y2[2]));
        y2 = y1;
        y1 = [o0, o1, o2];
        if n >= 0 {
            out[n as usize] = o0 + (o1 + o2);
        }
    }
}

#[allow(dead_code)]
fn edge_vals(input: &[f32], width: usize, n: isize, n_radius: isize) -> (f32, f32) {
    let left = n - n_radius - 1;
    let right = n + n_radius - 1;
    let l = if left >= 0 { input[left as usize] } else { 0.0 };
    let r = if right < width as isize { input[right as usize] } else { 0.0 };
    (l, r)
}

#[allow(dead_code)]
fn round_up_to(x: usize, mul: usize) -> usize {
    (x + mul - 1) / mul * mul
}

pub fn fast_gaussian(rg: &RecursiveGaussian, input: &Plane, temp: &mut Plane, out: &mut Plane) {
    let width = input.width;
    let height = input.height;
    for y in 0..height {
        let (rin, rout) = (input.row(y), temp.row_mut(y));
        fast_gaussian1d(rg, rin, width, rout);
    }
    fast_gaussian_vertical(rg, temp, out);
}

fn fast_gaussian_vertical(rg: &RecursiveGaussian, input: &Plane, out: &mut Plane) {
    let width = input.width;
    let height = input.height;
    let n_radius = rg.radius as isize;
    let n2 = [rg.n2[0], rg.n2[4], rg.n2[8]];
    let d1 = [rg.d1[0], rg.d1[4], rg.d1[8]];

    for x in 0..width {
        let mut y1 = [0.0f32; 3];
        let mut y2 = [0.0f32; 3];

        for n in -n_radius + 1..height as isize {
            let top = n - n_radius - 1;
            let bottom = n + n_radius - 1;
            let t = if top >= 0 { input.row(top as usize)[x] } else { 0.0 };
            let b = if (bottom as usize) < height { input.row(bottom as usize)[x] } else { 0.0 };
            let s = if top >= 0 { t + b } else { b };

            let mut acc = 0.0f32;
            for k in 0..3 {
                let o = n2[k].mul_add(s, (-d1[k]).mul_add(y1[k], -y2[k]));
                y2[k] = y1[k];
                y1[k] = o;
                acc += o;
            }
            if n >= 0 {
                out.row_mut(n as usize)[x] = acc;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Plane;

    fn load_golden() -> (Vec<f32>, Vec<[f32; 3]>, usize) {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests_data/gauss_golden.txt");
        let text = std::fs::read_to_string(path).unwrap();
        let mut h = Vec::new();
        let mut v = Vec::new();
        for line in text.lines() {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.is_empty() {
                continue;
            }
            if p[0] == "H" {
                h.push(p[2].parse().unwrap());
            } else if p[0] == "V" {
                v.push([
                    p[2].parse().unwrap(),
                    p[3].parse().unwrap(),
                    p[4].parse().unwrap(),
                ]);
            }
        }
        (h, v, 8)
    }

    #[test]
    fn vertical_matches_libjxl() {
        let (_, v, w) = load_golden();
        let h = v.len();
        let rg = create_recursive_gaussian(1.5);
        let mut input = Plane::new(w, h);
        for y in 0..h {
            for x in 0..w {
                input.row_mut(y)[x] = 0.01 * x as f32 + 0.1 * (y + 1) as f32;
            }
        }
        let mut tmp = Plane::new(w, h);
        let mut out = Plane::new(w, h);
        fast_gaussian(&rg, &input, &mut tmp, &mut out);
        for y in 0..h {
            for (k, x) in [0usize, 3, 7].iter().enumerate() {
                let got = out.row(y)[*x];
                let want = v[y][k];
                let rel = (got - want).abs() / want.abs().max(1.0);
                assert!(rel < 1e-5, "V y={y} x={x} got {got} want {want}");
            }
        }
    }
}
