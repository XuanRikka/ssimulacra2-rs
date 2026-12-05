use crate::io::Image;
use moxcms::{ColorProfile, Layout, TransformOptions};

pub fn to_srgb(img: &Image) -> Result<Image, String> {
    let Some(icc) = img.icc_profile.as_ref() else {
        return Ok(clone_image(img));
    };

    let src = match ColorProfile::new_from_slice(icc) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Warning: error setting ICC profile, assuming sRGB ({})", e);
            return Ok(clone_image(img));
        }
    };

    if src.color_space == moxcms::DataColorSpace::Cmyk {
        return Err("Embedded ICC is CMYK".to_string());
    }

    let src_is_gray = src.color_space == moxcms::DataColorSpace::Gray;
    if src_is_gray != img.source_gray {
        return Err("Embedded ICC does not match image color type".to_string());
    }

    let dst = ColorProfile::new_srgb();
    let src_layout = if src_is_gray { Layout::Gray } else { Layout::Rgb };

    let mut src_buf = Vec::with_capacity(img.pixels.len() * src_layout.channels());
    for p in &img.pixels {
        if src_is_gray {
            src_buf.push(to_u16(p.r));
        } else {
            src_buf.extend_from_slice(&[to_u16(p.r), to_u16(p.g), to_u16(p.b)]);
        }
    }

    let transform = src
        .create_transform_16bit(src_layout, &dst, Layout::Rgb, TransformOptions::default())
        .map_err(|e| format!("Could not create color transform: {}", e))?;

    let mut dst_buf = vec![0u16; img.pixels.len() * 3];
    transform
        .transform(&src_buf, &mut dst_buf)
        .map_err(|e| format!("Color transform failed: {}", e))?;

    let pixels = dst_buf
        .chunks_exact(3)
        .map(|c| crate::io::RgbF {
            r: c[0] as f32 / 65535.0,
            g: c[1] as f32 / 65535.0,
            b: c[2] as f32 / 65535.0,
        })
        .collect();

    Ok(Image {
        width: img.width,
        height: img.height,
        pixels,
        alpha: img.alpha.clone(),
        linear: img.linear,
        icc_profile: None,
        source_gray: false,
    })
}

fn to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u16
}

fn clone_image(img: &Image) -> Image {
    Image {
        width: img.width,
        height: img.height,
        pixels: img.pixels.clone(),
        alpha: img.alpha.clone(),
        linear: img.linear,
        icc_profile: None,
        source_gray: img.source_gray,
    }
}
