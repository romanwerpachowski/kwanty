use gif::{Encoder, Frame, Repeat};
use ndarray::Array2;
use num_complex::Complex;
use std::error::Error;
use std::fs::File;
use std::io;
use std::path::Path;

pub fn save_psi_frames_as_gif<P: AsRef<Path>>(
    path: P,
    psi_frames: &[Array2<Complex<f64>>],
    frame_delay_cs: u16,
) -> Result<(), Box<dyn Error>> {
    if psi_frames.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "psi_frames is empty").into());
    }

    let height = psi_frames[0].nrows();
    let width = psi_frames[0].ncols();
    if width == 0 || height == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "psi frame has zero size").into());
    }
    if width > u16::MAX as usize || height > u16::MAX as usize {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "psi frame dimensions exceed GIF limits").into());
    }

    for frame in psi_frames {
        if frame.nrows() != height || frame.ncols() != width {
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
    let mut encoder = Encoder::new(&mut output, width as u16, height as u16, &[])?;
    encoder.set_repeat(Repeat::Infinite)?;

    for psi in psi_frames {
        let mut rgb = vec![0_u8; width * height * 3];
        for i in 0..height {
            for j in 0..width {
                let idx = (i * width + j) * 3;
                // Sqrt improves low-intensity visibility in the rendered frames.
                let intensity = (psi[(i, j)].norm_sqr() / max_intensity).clamp(0.0, 1.0).sqrt();
                let value = (intensity * 255.0).round() as u8;
                rgb[idx] = value;
                rgb[idx + 1] = value;
                rgb[idx + 2] = value;
            }
        }

        let mut frame = Frame::from_rgb_speed(width as u16, height as u16, &rgb, 10);
        frame.delay = frame_delay_cs;
        encoder.write_frame(&frame)?;
    }

    Ok(())
}
