use image::ImageDecoder;

#[derive(Clone, Copy, Default)]
pub struct RgbF {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<RgbF>,
    pub alpha: Option<Vec<f32>>,
    pub linear: bool,
    pub icc_profile: Option<Vec<u8>>,
    pub source_gray: bool,
}

pub fn load(path: &str) -> Result<Image, String> {
    let file = std::fs::File::open(path)
        .map_err(|e| format!("Could not load image: {} ({})", path, e))?;
    let reader = std::io::BufReader::new(file);
    let reader = image::ImageReader::new(reader).with_guessed_format().map_err(|e| e.to_string())?;

    let linear = false;

    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    let icc_profile = decoder.icc_profile().map_err(|e| e.to_string())?;
    let dynamic = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    let (width, height) = (dynamic.width() as usize, dynamic.height() as usize);
    let source_gray = matches!(
        dynamic.color(),
        image::ColorType::L8
            | image::ColorType::L16
            | image::ColorType::La8
            | image::ColorType::La16
    );
    let mut pixels = Vec::with_capacity(width * height);
    let mut alpha = None;

    match dynamic {
        image::DynamicImage::ImageRgba8(img) => {
            alpha = Some(Vec::with_capacity(width * height));
            for p in img.pixels() {
                pixels.push(RgbF {
                    r: p[0] as f32 / 255.0,
                    g: p[1] as f32 / 255.0,
                    b: p[2] as f32 / 255.0,
                });
                alpha.as_mut().unwrap().push(p[3] as f32 / 255.0);
            }
        }
        image::DynamicImage::ImageRgba16(img) => {
            alpha = Some(Vec::with_capacity(width * height));
            for p in img.pixels() {
                pixels.push(RgbF {
                    r: p[0] as f32 / 65535.0,
                    g: p[1] as f32 / 65535.0,
                    b: p[2] as f32 / 65535.0,
                });
                alpha.as_mut().unwrap().push(p[3] as f32 / 65535.0);
            }
        }
        image::DynamicImage::ImageRgb8(img) => {
            for p in img.pixels() {
                pixels.push(RgbF {
                    r: p[0] as f32 / 255.0,
                    g: p[1] as f32 / 255.0,
                    b: p[2] as f32 / 255.0,
                });
            }
        }
        image::DynamicImage::ImageRgb16(img) => {
            for p in img.pixels() {
                pixels.push(RgbF {
                    r: p[0] as f32 / 65535.0,
                    g: p[1] as f32 / 65535.0,
                    b: p[2] as f32 / 65535.0,
                });
            }
        }
        image::DynamicImage::ImageLuma8(img) => {
            for p in img.pixels() {
                let v = p[0] as f32 / 255.0;
                pixels.push(RgbF { r: v, g: v, b: v });
            }
        }
        image::DynamicImage::ImageLuma16(img) => {
            for p in img.pixels() {
                let v = p[0] as f32 / 65535.0;
                pixels.push(RgbF { r: v, g: v, b: v });
            }
        }
        image::DynamicImage::ImageLumaA8(img) => {
            alpha = Some(Vec::with_capacity(width * height));
            for p in img.pixels() {
                let v = p[0] as f32 / 255.0;
                pixels.push(RgbF { r: v, g: v, b: v });
                alpha.as_mut().unwrap().push(p[1] as f32 / 255.0);
            }
        }
        image::DynamicImage::ImageLumaA16(img) => {
            alpha = Some(Vec::with_capacity(width * height));
            for p in img.pixels() {
                let v = p[0] as f32 / 65535.0;
                pixels.push(RgbF { r: v, g: v, b: v });
                alpha.as_mut().unwrap().push(p[1] as f32 / 65535.0);
            }
        }
        _ => return Err(format!("Unsupported pixel format in {}", path)),
    }

    Ok(Image {
        width,
        height,
        pixels,
        alpha,
        linear,
        icc_profile,
        source_gray,
    })
}
