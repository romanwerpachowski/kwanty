use gif::{Encoder, Frame, Repeat};
use ndarray::Array2;
use num_complex::Complex;
use std::error::Error;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Stdio};

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub enum ColorMap {
    Viridis,
    Magma,
    Turbo,
    Grayscale,
}

#[derive(Debug, Clone, Copy)]
pub struct MovieOptions {
    pub frame_delay_cs: u16,
    pub color_map: ColorMap,
    pub pixel_size: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum MovieFormat {
    Gif,
    Mp4,
}

pub trait MovieWriter {
    fn write(
        &self,
        path: &Path,
        width: usize,
        height: usize,
        frames: &[Vec<u8>],
        frame_delay_cs: u16,
    ) -> Result<(), Box<dyn Error>>;
}

pub struct GifMovieWriter;
pub struct Mp4MovieWriter;

fn gradient_color(t: f64, stops: &[(f64, [u8; 3])]) -> [u8; 3] {
    if stops.is_empty() {
        return [0, 0, 0];
    }

    let t = t.clamp(0.0, 1.0);
    for window in stops.windows(2) {
        let (t0, c0) = (window[0].0, window[0].1);
        let (t1, c1) = (window[1].0, window[1].1);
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
        ColorMap::Viridis => gradient_color(
            t,
            &[
                (0.0, [68, 1, 84]),
                (0.25, [59, 82, 139]),
                (0.5, [33, 145, 140]),
                (0.75, [94, 201, 98]),
                (1.0, [253, 231, 37]),
            ],
        ),
        ColorMap::Magma => gradient_color(
            t,
            &[
                (0.0, [0, 0, 4]),
                (0.25, [81, 18, 123]),
                (0.5, [182, 55, 121]),
                (0.75, [251, 140, 60]),
                (1.0, [252, 253, 191]),
            ],
        ),
        ColorMap::Turbo => gradient_color(
            t,
            &[
                (0.0, [48, 18, 59]),
                (0.25, [50, 121, 246]),
                (0.5, [61, 252, 155]),
                (0.75, [254, 178, 45]),
                (1.0, [122, 4, 3]),
            ],
        ),
        ColorMap::Grayscale => {
            let value = (t.clamp(0.0, 1.0) * 255.0).round() as u8;
            [value, value, value]
        }
    }
}

fn render_rgb_frames(
    psi_frames: &[Array2<Complex<f64>>],
    options: MovieOptions,
) -> Result<(usize, usize, Vec<Vec<u8>>), Box<dyn Error>> {
    if options.pixel_size == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "pixel_size must be greater than 0",
        )
        .into());
    }
    if psi_frames.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "psi_frames is empty").into());
    }

    let psi_width = psi_frames[0].nrows();
    let psi_height = psi_frames[0].ncols();
    if psi_width == 0 || psi_height == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "psi frame has zero size").into());
    }
    for frame in psi_frames {
        if frame.dim() != psi_frames[0].dim() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "all psi frames must have the same shape",
            )
            .into());
        }
    }

    let width = psi_width
        .checked_mul(options.pixel_size)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "movie width is too large"))?;
    let height = psi_height
        .checked_mul(options.pixel_size)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "movie height is too large"))?;

    let mut max_intensity = psi_frames
        .iter()
        .flat_map(|frame| frame.iter())
        .map(|value| value.norm_sqr())
        .fold(0.0_f64, f64::max);
    if max_intensity <= f64::EPSILON {
        max_intensity = 1.0;
    }

    let mut rgb_frames = Vec::with_capacity(psi_frames.len());
    for (frame_idx, psi) in psi_frames.iter().enumerate() {
        let mut rgb = vec![0_u8; width * height * 3];
        for x_idx in 0..psi_width {
            for y_idx in 0..psi_height {
                let intensity = (psi[(x_idx, y_idx)].norm_sqr() / max_intensity)
                    .clamp(0.0, 1.0)
                    .sqrt();
                let color = color_from_map(intensity, options.color_map);
                for dx in 0..options.pixel_size {
                    for dy in 0..options.pixel_size {
                        let pixel_x = x_idx * options.pixel_size + dx;
                        let pixel_y = (psi_height - 1 - y_idx) * options.pixel_size + dy;
                        let index = (pixel_y * width + pixel_x) * 3;
                        rgb[index..index + 3].copy_from_slice(&color);
                    }
                }
            }
        }
        let progress_bar_length = width * (frame_idx + 1) / psi_frames.len();
        for pixel_x in 0..progress_bar_length {
            let index = ((height - 1) * width + pixel_x) * 3;
            rgb[index..index + 3].copy_from_slice(&[255, 255, 255]);
        }
        rgb_frames.push(rgb);
    }

    Ok((width, height, rgb_frames))
}

impl MovieWriter for GifMovieWriter {
    fn write(
        &self,
        path: &Path,
        width: usize,
        height: usize,
        frames: &[Vec<u8>],
        frame_delay_cs: u16,
    ) -> Result<(), Box<dyn Error>> {
        if width > u16::MAX as usize || height > u16::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "movie dimensions exceed GIF limits",
            )
            .into());
        }
        let mut output = File::create(path)?;
        let mut encoder = Encoder::new(&mut output, width as u16, height as u16, &[])?;
        encoder.set_repeat(Repeat::Infinite)?;
        for rgb in frames {
            let mut frame = Frame::from_rgb_speed(width as u16, height as u16, rgb, 10);
            frame.delay = frame_delay_cs;
            encoder.write_frame(&frame)?;
        }
        Ok(())
    }
}

impl MovieWriter for Mp4MovieWriter {
    fn write(
        &self,
        path: &Path,
        width: usize,
        height: usize,
        frames: &[Vec<u8>],
        frame_delay_cs: u16,
    ) -> Result<(), Box<dyn Error>> {
        let frame_rate = 100.0 / f64::from(frame_delay_cs.max(1));
        let ffmpeg = std::env::var_os("FFMPEG").unwrap_or_else(|| "ffmpeg".into());
        let mut child = Command::new(ffmpeg)
            .args([
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                &format!("{width}x{height}"),
                "-framerate",
                &format!("{frame_rate:.6}"),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt",
                "yuv420p",
                path.to_str().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "MP4 path is not valid UTF-8")
                })?,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;

        let mut stdin = child.stdin.take().expect("FFmpeg stdin was requested");
        for frame in frames {
            stdin.write_all(frame)?;
        }
        drop(stdin);
        let output = child.wait_with_output()?;
        if !output.status.success() {
            return Err(io::Error::other(format!(
                "FFmpeg failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ))
            .into());
        }
        Ok(())
    }
}

pub fn save_psi_frames_as_movie<P: AsRef<Path>>(
    path: P,
    psi_frames: &[Array2<Complex<f64>>],
    options: MovieOptions,
    format: MovieFormat,
) -> Result<(), Box<dyn Error>> {
    let (width, height, frames) = render_rgb_frames(psi_frames, options)?;
    match format {
        MovieFormat::Gif => GifMovieWriter.write(
            path.as_ref(),
            width,
            height,
            &frames,
            options.frame_delay_cs,
        ),
        MovieFormat::Mp4 => Mp4MovieWriter.write(
            path.as_ref(),
            width,
            height,
            &frames,
            options.frame_delay_cs,
        ),
    }
}

pub fn save_psi_frames_as_gif<P: AsRef<Path>>(
    path: P,
    psi_frames: &[Array2<Complex<f64>>],
    frame_delay_cs: u16,
    color_map: ColorMap,
    pixel_size: usize,
) -> Result<(), Box<dyn Error>> {
    save_psi_frames_as_movie(
        path,
        psi_frames,
        MovieOptions {
            frame_delay_cs,
            color_map,
            pixel_size,
        },
        MovieFormat::Gif,
    )
}
