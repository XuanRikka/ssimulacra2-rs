use aligned_vec::avec;

#[derive(Clone)]
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Plane {
    pub fn new(width: usize, height: usize) -> Self {
        Plane {
            width,
            height,
            data: avec![[64] | 0.0; width * height].to_vec(),
        }
    }

    pub fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.width..(y + 1) * self.width]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [f32] {
        &mut self.data[y * self.width..(y + 1) * self.width]
    }
}

pub struct Image3 {
    pub width: usize,
    pub height: usize,
    pub planes: [Plane; 3],
}

impl Image3 {
    pub fn new(width: usize, height: usize) -> Self {
        Image3 {
            width,
            height,
            planes: [
                Plane::new(width, height),
                Plane::new(width, height),
                Plane::new(width, height),
            ],
        }
    }
}
