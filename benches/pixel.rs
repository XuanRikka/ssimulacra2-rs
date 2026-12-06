use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

use ssimulacra2_rs::{io, metric};

const ORIG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests_data/orig.png");
const DIST: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests_data/noisy.png");

fn whole_pipeline(c: &mut Criterion) {
    let orig = io::load(ORIG).expect("load original");
    let dist = io::load(DIST).expect("load distorted");

    let mut group = c.benchmark_group("compute");
    group.throughput(Throughput::Elements((orig.width * orig.height) as u64));
    group.bench_function("whole", |b| {
        b.iter(|| metric::compute(black_box(&orig), black_box(&dist), 0.5).score())
    });
    group.finish();
}

criterion_group!(benches, whole_pipeline);
criterion_main!(benches);
