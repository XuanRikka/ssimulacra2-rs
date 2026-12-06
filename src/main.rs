use ssimulacra2_rs::{cms, io, metric};

use jxl_image_rs_integration::register_image_decoding_hook;

use std::process::ExitCode;

fn print_usage(argv0: &str) -> ExitCode {
    eprintln!("SSIMULACRA 2.1");
    eprintln!("Usage: {} original.png distorted.png", argv0);
    eprintln!("Returns a score in range -inf..100, which correlates to subjective visual quality:");
    eprintln!("     negative scores: extremely low quality, very strong distortion");
    eprintln!("     10 = very low quality");
    eprintln!("     30 = low quality");
    eprintln!("     50 = medium quality");
    eprintln!("     70 = high quality");
    eprintln!("     80 = very high quality");
    eprintln!("     85 = excellent quality");
    eprintln!("     90 = visually lossless");
    eprintln!("     100 = mathematically lossless");
    ExitCode::from(1)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        return print_usage(args.first().map(String::as_str).unwrap_or("ssimulacra2"));
    }

    register_image_decoding_hook();

    let orig = match io::load(&args[1]) {
        Ok(img) => img,
        Err(e) => {
            eprintln!("Could not load original image: {}", e);
            return ExitCode::from(1);
        }
    };
    if orig.width < 8 || orig.height < 8 {
        eprintln!("Minimum image size is 8x8 pixels");
        return ExitCode::from(1);
    }
    let orig = match cms::to_srgb(&orig) {
        Ok(img) => img,
        Err(e) => {
            eprintln!("Could not convert original image: {}", e);
            return ExitCode::from(1);
        }
    };

    let dist = match io::load(&args[2]) {
        Ok(img) => img,
        Err(e) => {
            eprintln!("Could not load distorted image: {}", e);
            return ExitCode::from(1);
        }
    };
    if orig.width != dist.width || orig.height != dist.height {
        eprintln!("Image size mismatch");
        return ExitCode::from(1);
    }
    let dist = match cms::to_srgb(&dist) {
        Ok(img) => img,
        Err(e) => {
            eprintln!("Could not convert distorted image: {}", e);
            return ExitCode::from(1);
        }
    };

    if orig.alpha.is_none() {
        let msssim = metric::compute(&orig, &dist, 0.5);
        println!("{:.8}", msssim.score());
    } else {
        let m0 = metric::compute(&orig, &dist, 0.1);
        let m1 = metric::compute(&orig, &dist, 0.9);
        println!("{:.8}", m0.score().min(m1.score()));
    }
    ExitCode::SUCCESS
}
