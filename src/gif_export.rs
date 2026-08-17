use gif::{Encoder, Frame, Repeat};
use ndarray::Array2;
use num_complex::Complex;
use std::error::Error;
use std::fs::File;
use std::io;
use std::path::Path;

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub enum ColorMap {
    Viridis,
    Magma,
    Turbo,
    Grayscale,
}

fn gradient_color(t: f64, stops: &[(f64, [u8; 3])]) -> [u8; 3] {
    if stops.is_empty() {
        return [0, 0, 0];
    }

    let t = t.clamp(0.0, 1.0);
    for w in stops.windows(2) {
        let (t0, c0) = (w[0].0, w[0].1);
        let (t1, c1) = (w[1].0, w[1].1);
        if t <= t1 {
            let alpha = if (t1 - t0).abs() <= f64::EPSILON {
                0.0
            } else {
                (t - t0) / (t1 - t0)
            };
            let r = (c0[0] as f64 + alpha * (c1[0] as f64 - c0[0] as f64)).round() as u8;
            let g = (c0[1] as f64 + alpha * (c1[1] as f64 - c0[1] as f64)).round() as u8;
            let b = (c0[2] as f64 + alpha * (c1[2] as f64 - c0[2] as f64)).round() as u8;
            return [r, g, b];
        }
    }

    stops[stops.len() - 1].1
}

fn color_from_map(t: f64, color_map: ColorMap) -> [u8; 3] {
    match color_map {
        ColorMap::Viridis => {
            // Anchor colors sampled from a viridis-like gradient.
            const STOPS: &[(f64, [u8; 3])] = &[
                (0.0, [68, 1, 84]),
                (0.25, [59, 82, 139]),
                (0.5, [33, 145, 140]),
                (0.75, [94, 201, 98]),
                (1.0, [253, 231, 37]),
            ];
            gradient_color(t, STOPS)
        }
        ColorMap::Magma => {
            const STOPS: &[(f64, [u8; 3])] = &[
                (0.0, [0, 0, 4]),
                (0.25, [81, 18, 123]),
                (0.5, [182, 55, 121]),
                (0.75, [251, 140, 60]),
                (1.0, [252, 253, 191]),
            ];
            gradient_color(t, STOPS)
        }
        ColorMap::Turbo => {
            const STOPS: &[(f64, [u8; 3])] = &[
                (0.0, [48, 18, 59]),
                (0.25, [50, 121, 246]),
                (0.5, [61, 252, 155]),
                (0.75, [254, 178, 45]),
                (1.0, [122, 4, 3]),
            ];
            gradient_color(t, STOPS)
        }
        ColorMap::Grayscale => {
            let value = (t.clamp(0.0, 1.0) * 255.0).round() as u8;
            [value, value, value]
        }
    }
}

pub fn save_psi_frames_as_gif<P: AsRef<Path>>(
    path: P,
    psi_frames: &[Array2<Complex<f64>>],
    frame_delay_cs: u16,
    color_map: ColorMap,
    pixel_size: usize,
) -> Result<(), Box<dyn Error>> {    
    /*
    Saves a sequence of 2D wavefunction frames as an animated GIF.

    Arguments:
    - `path`: The file path to save the GIF.
    - `psi_frames`: A slice of 2D arrays representing the wavefunction at each time step.
    - `frame_delay_cs`: Delay between frames in centiseconds (1/100 of a second).
    - `color_map`: The color map to use for visualizing the wavefunction intensity.
    - `pixel_size`: The size of each pixel in the output GIF (for scaling).
    */
    if pixel_size == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "pixel_size must be greater than 0").into());
    }
    if psi_frames.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "psi_frames is empty").into());
    }
    if psi_frames[0].nrows() == 0 || psi_frames[0].ncols() == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "psi frame has zero size").into());
    }

    let psi_width = psi_frames[0].nrows();
    let psi_height = psi_frames[0].ncols();

    let img_width = psi_width * pixel_size;
    let img_height = psi_height * pixel_size + 1; // add 1 to height to account for the extra row at the bottom for the progress bar
    
    if img_width > u16::MAX as usize || img_height > u16::MAX as usize {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "psi frame dimensions exceed GIF limits").into());
    }

    for frame in psi_frames {
        if frame.nrows() != psi_frames[0].nrows() || frame.ncols() != psi_frames[0].ncols() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "all psi frames must have the same shape",
            )
            .into());
        }
    }

    let mut max_intensity = 0.0_f64;
    for frame in psi_frames {
        for value in frame {
            max_intensity = max_intensity.max(value.norm_sqr());
        }
    }
    if max_intensity <= f64::EPSILON {
        max_intensity = 1.0;
    }

    let mut output = File::create(path)?;
    let mut encoder = Encoder::new(&mut output, img_width as u16, img_height as u16, &[])?;
    encoder.set_repeat(Repeat::Infinite)?;

    let mut rgb = vec![0_u8; img_width * img_height * 3];
    for (frame_idx, psi) in psi_frames.iter().enumerate() {
        for x_idx in 0..psi_width {
            for y_idx in 0..psi_height {
                // Sqrt improves low-intensity visibility in the rendered frames.
                let intensity = (psi[(x_idx, y_idx)].norm_sqr() / max_intensity).clamp(0.0, 1.0).sqrt();
                let color = color_from_map(intensity, color_map);
                for dx in 0..pixel_size {
                    for dy in 0..pixel_size {
                        let pixel_x = x_idx * pixel_size + dx;
                        let pixel_y = (psi_height - 1 - y_idx) * pixel_size + dy;
                        let idx = (pixel_y * img_width + pixel_x) * 3;
                        rgb[idx] = color[0];
                        rgb[idx + 1] = color[1];
                        rgb[idx + 2] = color[2];
                    }
                }
            }
        }
        let progress_bar_length = img_width * (frame_idx + 1) / psi_frames.len();
        for x_idx in 0..progress_bar_length {
            let pixel_y = img_height - 1; // bottom row
            let idx = (pixel_y * img_width + x_idx) * 3;
            rgb[idx] = 255;
            rgb[idx + 1] = 255;
            rgb[idx + 2] = 255;
        }

        let mut frame = Frame::from_rgb_speed(img_width as u16, img_height as u16, &rgb, 10);
        frame.delay = frame_delay_cs;
        encoder.write_frame(&frame)?;
    }

    Ok(())
}
