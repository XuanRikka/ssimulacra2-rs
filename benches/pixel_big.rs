use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

use ssimulacra2_rs::{io, metric};
use ssimulacra2_rs::io::{Image, RgbF};

const ORIG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests_data/orig.png");
const DIST: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests_data/noisy.png");

pub fn tile_2x2(img: &Image) -> Image {
    let w = img.width;
    let h = img.height;
    let nw = w * 2;
    let nh = h * 2;

    let mut pixels = vec![RgbF::default(); nw * nh];
    let src = &img.pixels;

    for y in 0..h {
        let src_row = &src[y * w..(y + 1) * w];

        let up = y * nw;
        pixels[up..up + w].copy_from_slice(src_row);
        pixels[up + w..up + 2 * w].copy_from_slice(src_row);

        let down = (y + h) * nw;
        pixels[down..down + w].copy_from_slice(src_row);
        pixels[down + w..down + 2 * w].copy_from_slice(src_row);
    }

    Image {
        width: nw,
        height: nh,
        pixels,
        alpha: None,
        linear: img.linear,
        icc_profile: img.icc_profile.clone(),
        source_gray: img.source_gray,
    }
}

fn whole_pipeline(c: &mut Criterion) {
    let orig = io::load(ORIG).expect("load original");
    let dist = io::load(DIST).expect("load distorted");

    let orig = tile_2x2(&orig);
    let dist = tile_2x2(&dist);

    let mut group = c.benchmark_group("compute_big");
    group.throughput(Throughput::Elements((orig.width * orig.height) as u64));
    group.bench_function("whole", |b| {
        b.iter(|| metric::compute(black_box(&orig), black_box(&dist), 0.5).score())
    });
    group.finish();
}

criterion_group!(benches, whole_pipeline);
criterion_main!(benches);
