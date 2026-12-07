use fearless_simd::{dispatch, Simd, SimdBase, Level};
use fearless_simd_macros::simd;
use crate::color::{make_positive_xyb, make_positive_xyb_simd, premul_absorb, srgb_to_linear, to_xyb, to_xyb_simd};
use crate::gauss::{RecursiveGaussian, create_recursive_gaussian, fast_gaussian};
use crate::image::{Image3, Plane};
use crate::io::Image;
use crate::weights::{Msssim, MsssimScale};

const K_C2: f32 = 0.0009;
const K_NUM_SCALES: usize = 6;
const INTENSITY_TARGET: f32 = 255.0;

#[derive(Clone)]
pub struct Gaussian {
    pub rg: RecursiveGaussian,
    pub temp: Plane,
}

fn downsample(inp: &Image3, fx: usize, fy: usize) -> Image3 {
    let out_xsize = (inp.width + fx - 1) / fx;
    let out_ysize = (inp.height + fy - 1) / fy;
    let mut out = Image3::new(out_xsize, out_ysize);
    let normalize = 1.0f32 / (fx * fy) as f32;
    for c in 0..3 {
        for oy in 0..out_ysize {
            for ox in 0..out_xsize {
                let mut sum = 0.0f32;
                for iy in 0..fy {
                    for ix in 0..fx {
                        let x = std::cmp::min(ox * fx + ix, inp.width - 1);
                        let y = std::cmp::min(oy * fy + iy, inp.height - 1);
                        sum += inp.planes[c].data[y * inp.width + x];
                    }
                }
                out.planes[c].data[oy * out_xsize + ox] = sum * normalize;
            }
        }
    }
    out
}

fn multiply(a: &Image3, b: &Image3, mul: &mut Image3) {
    for c in 0..3 {
        for y in 0..a.height {
            let (ra, rb) = (&a.planes[c].row(y), &b.planes[c].row(y));
            let ro = mul.planes[c].row_mut(y);
            for x in 0..a.width {
                ro[x] = ra[x] * rb[x];
            }
        }
    }
}

fn tothe4th(mut x: f64) -> f64 {
    x *= x;
    x *= x;
    x
}

fn ssim_map(
    m1: &Image3,
    m2: &Image3,
    s11: &Image3,
    s22: &Image3,
    s12: &Image3,
    plane_averages: &mut [f64; 6],
) {
    let one_per_pixels = 1.0 / (m1.height * m1.width) as f64;
    for c in 0..3 {
        let mut sum1 = [0.0f64; 2];
        for y in 0..m1.height {
            let r_m1 = m1.planes[c].row(y);
            let r_m2 = m2.planes[c].row(y);
            let r_s11 = s11.planes[c].row(y);
            let r_s22 = s22.planes[c].row(y);
            let r_s12 = s12.planes[c].row(y);
            for x in 0..m1.width {
                let mu1 = r_m1[x];
                let mu2 = r_m2[x];
                let mu11 = mu1 * mu1;
                let mu22 = mu2 * mu2;
                let mu12 = mu1 * mu2;

                let num_m = 1.0 - (mu1 - mu2) * (mu1 - mu2);
                let num_s = 2.0 * (r_s12[x] - mu12) + K_C2;
                let denom_s = (r_s11[x] - mu11) + (r_s22[x] - mu22) + K_C2;

                let d = (1.0f64 - (num_m * num_s / denom_s) as f64).max(0.0);
                sum1[0] += d;
                sum1[1] += tothe4th(d);
            }
        }
        plane_averages[c * 2] = one_per_pixels * sum1[0];
        plane_averages[c * 2 + 1] = (one_per_pixels * sum1[1]).sqrt().sqrt();
    }
}

fn edge_diff_map(
    img1: &Image3,
    mu1: &Image3,
    img2: &Image3,
    mu2: &Image3,
    plane_averages: &mut [f64; 12],
) {
    let one_per_pixels = 1.0 / (img1.height * img1.width) as f64;
    for c in 0..3 {
        let mut sum1 = [0.0f64; 4];
        for y in 0..img1.height {
            let r1 = img1.planes[c].row(y);
            let r2 = img2.planes[c].row(y);
            let rm1 = mu1.planes[c].row(y);
            let rm2 = mu2.planes[c].row(y);
            for x in 0..img1.width {
                let d1 = (1.0 + (r2[x] - rm2[x]).abs() as f64) / (1.0 + (r1[x] - rm1[x]).abs() as f64)
                    - 1.0;

                let artifact = d1.max(0.0);
                sum1[0] += artifact;
                sum1[1] += tothe4th(artifact);

                let detail_lost = (-d1).max(0.0);
                sum1[2] += detail_lost;
                sum1[3] += tothe4th(detail_lost);
            }
        }
        plane_averages[c * 4] = one_per_pixels * sum1[0];
        plane_averages[c * 4 + 1] = (one_per_pixels * sum1[1]).sqrt().sqrt();
        plane_averages[c * 4 + 2] = one_per_pixels * sum1[2];
        plane_averages[c * 4 + 3] = (one_per_pixels * sum1[3]).sqrt().sqrt();
    }
}

pub fn to_linear_srgb(img: &Image) -> Image3 {
    let mut out = Image3::new(img.width, img.height);
    for i in 0..img.pixels.len() {
        let p = img.pixels[i];
        let (r, g, b) = if img.linear {
            (p.r, p.g, p.b)
        } else {
            (srgb_to_linear(p.r), srgb_to_linear(p.g), srgb_to_linear(p.b))
        };
        out.planes[0].data[i] = r;
        out.planes[1].data[i] = g;
        out.planes[2].data[i] = b;
    }
    out
}

pub fn alpha_blend(img: &Image, bg: f32) -> Image {
    let Some(alpha) = img.alpha.as_ref() else {
        return Image {
            width: img.width,
            height: img.height,
            pixels: img.pixels.clone(),
            alpha: None,
            linear: img.linear,
            icc_profile: None,
            source_gray: img.source_gray,
        };
    };
    let mut pixels = img.pixels.clone();
    for i in 0..pixels.len() {
        let a = alpha[i];
        pixels[i].r = a * pixels[i].r + (1.0 - a) * bg;
        pixels[i].g = a * pixels[i].g + (1.0 - a) * bg;
        pixels[i].b = a * pixels[i].b + (1.0 - a) * bg;
    }
    Image {
        width: img.width,
        height: img.height,
        pixels,
        alpha: None,
        linear: img.linear,
        icc_profile: None,
        source_gray: img.source_gray,
    }
}

pub fn encode_xyb(linear: &Image3, out: &mut Image3)
{
    let level = Level::new();

    if level.is_fallback()
    {
        encode_xyb_scale(linear, out);
    }
    else
    {
        dispatch!(
            level, simd =>
            encode_xyb_simd(simd, linear, out)
        );
    }
}

pub fn encode_xyb_scale(linear: &Image3, out: &mut Image3)
{
    let pa = premul_absorb(INTENSITY_TARGET);
    for y in 0..linear.height {
        let a = linear.planes[0].row(y);
        let b = linear.planes[1].row(y);
        let c = linear.planes[2].row(y);
        for x in 0..linear.width {
            let (px, py, pb) = to_xyb(a[x], b[x], c[x], &pa);
            let (ox, oy, ob) = make_positive_xyb(px, py, pb);
            out.planes[0].data[y * out.width + x] = ox;
            out.planes[1].data[y * out.width + x] = oy;
            out.planes[2].data[y * out.width + x] = ob;
        }
    }
}

#[simd]
pub fn encode_xyb_simd<S: Simd>(simd: S, linear: &Image3, out: &mut Image3)
{
    let pa = premul_absorb(INTENSITY_TARGET);
    let simd_size = S::f32s::LEN;

    let [p0, p1, p2, ..] = &linear.planes else {
        panic!("image must have at least 3 planes");
    };
    let [o0, o1, o2, ..] = &mut out.planes else {
        panic!("image must have at least 3 planes");
    };

    let n = p0.data.len();
    let vec_end = n - n % simd_size;

    for s in (0..vec_end).step_by(simd_size) {
        let e = s + simd_size;
        let a_s = S::f32s::from_slice(simd, &p0.data[s..e]);
        let b_s = S::f32s::from_slice(simd, &p1.data[s..e]);
        let c_s = S::f32s::from_slice(simd, &p2.data[s..e]);

        let (px, py, pb) = to_xyb_simd(simd, a_s, b_s, c_s, &pa);
        let (ox, oy, ob) = make_positive_xyb_simd(simd, px, py, pb);

        ox.store_slice(&mut o0.data[s..e]);
        oy.store_slice(&mut o1.data[s..e]);
        ob.store_slice(&mut o2.data[s..e]);
    }

    for i in vec_end..n {
        let (px, py, pb) = to_xyb(p0.data[i], p1.data[i], p2.data[i], &pa);
        let (x, y, b) = make_positive_xyb(px, py, pb);
        o0.data[i] = x;
        o1.data[i] = y;
        o2.data[i] = b;
    }
}

fn blur_plane(g: &mut Gaussian, src: &Plane) -> Plane {
    let mut out = Plane::new(src.width, src.height);
    fast_gaussian(&g.rg, src, &mut g.temp, &mut out);
    out
}

fn blur3(g: &mut Gaussian, src: &Image3) -> Image3 {
    let p0 = blur_plane(g, &src.planes[0]);
    let p1 = blur_plane(g, &src.planes[1]);
    let p2 = blur_plane(g, &src.planes[2]);
    Image3 {
        width: src.width,
        height: src.height,
        planes: [p0, p1, p2],
    }
}

fn shrink3(p: &mut Image3, w: usize, h: usize) {
    for pl in &mut p.planes {
        pl.width = w;
        pl.height = h;
        pl.data.truncate(w * h);
    }
    p.width = w;
    p.height = h;
}

pub fn compute(orig: &Image, dist: &Image, bg: f32) -> Msssim {
    let lin1 = to_linear_srgb(&alpha_blend(orig, bg));
    let lin2 = to_linear_srgb(&alpha_blend(dist, bg));

    let mut xyb1 = Image3::new(lin1.width, lin1.height);
    let mut xyb2 = Image3::new(lin2.width, lin2.height);
    encode_xyb(&lin1, &mut xyb1);
    encode_xyb(&lin2, &mut xyb2);

    let mut mul = Image3::new(xyb1.width, xyb1.height);
    let mut gauss = Gaussian {
        rg: create_recursive_gaussian(1.5),
        temp: Plane::new(xyb1.width, xyb1.height),
    };

    let mut lin1 = lin1;
    let mut lin2 = lin2;
    let mut msssim = Msssim { scales: Vec::new() };

    for scale in 0..K_NUM_SCALES {
        if xyb1.width < 8 || xyb1.height < 8 {
            break;
        }
        if scale > 0 {
            lin1 = downsample(&lin1, 2, 2);
            lin2 = downsample(&lin2, 2, 2);
            let (w, h) = (lin1.width, lin1.height);
            shrink3(&mut xyb1, w, h);
            shrink3(&mut xyb2, w, h);
            encode_xyb(&lin1, &mut xyb1);
            encode_xyb(&lin2, &mut xyb2);
        }
        let (w, h) = (xyb1.width, xyb1.height);
        shrink3(&mut mul, w, h);
        gauss.temp.width = w;
        gauss.temp.height = h;
        gauss.temp.data.truncate(w * h);
        gauss.temp.data.resize(w * h, 0.0);

        multiply(&xyb1, &xyb1, &mut mul);
        let sigma1_sq = blur3(&mut gauss, &mul);

        multiply(&xyb2, &xyb2, &mut mul);
        let sigma2_sq = blur3(&mut gauss, &mul);

        multiply(&xyb1, &xyb2, &mut mul);
        let sigma12 = blur3(&mut gauss, &mul);

        let mu1 = blur3(&mut gauss, &xyb1);
        let mu2 = blur3(&mut gauss, &xyb2);

        let mut sscale = MsssimScale {
            avg_ssim: [0.0; 6],
            avg_edgediff: [0.0; 12],
        };
        ssim_map(&mu1, &mu2, &sigma1_sq, &sigma2_sq, &sigma12, &mut sscale.avg_ssim);
        edge_diff_map(&xyb1, &mu1, &xyb2, &mu2, &mut sscale.avg_edgediff);
        msssim.scales.push(sscale);
    }
    msssim
}
