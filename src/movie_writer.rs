use clap::ValueEnum;
use gif::{Encoder, Frame, Repeat};
use ndarray::Array3;
use num_complex::Complex;
use std::error::Error;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use strum_macros::Display;

#[derive(Debug, Clone, Copy, ValueEnum, Display)]
/// Color palette used to map normalized wavefunction intensity to RGB.
pub enum ColorMap {
    /// Blue-green-yellow palette inspired by Viridis.
    Viridis,
    /// Black-purple-orange-yellow palette inspired by Magma.
    Magma,
    /// High-contrast blue-green-orange-red palette inspired by Turbo.
    Turbo,
    /// Maps intensity directly to grayscale.
    Grayscale,
}

#[derive(Debug, Clone, Copy, ValueEnum, Display)]
/// Axis along which the movie frames are ordered.
pub enum MovieFlowAxis {
    /// Time axis.
    T,
    /// X spatial axis.
    X,
    /// Y spatial axis.
    Y,
}

#[derive(Debug, Clone, Copy)]
/// Options shared by all movie output formats.
pub struct MovieOptions {
    /// Delay between frames, in centiseconds.
    pub frame_delay_cs: u16,
    /// Color map used to render wavefunction intensity.
    pub color_map: ColorMap,
    /// Number of output pixels used for each wavefunction sample.
    pub pixel_size: usize,
    /// Whether to use the square root of the intensity for color mapping.
    pub use_sqrt_intensity: bool,
    /// Axis along which the movie frames are ordered.
    pub movie_flow_axis: MovieFlowAxis,
}

#[derive(Debug, Clone, Copy)]
/// Output container used for the rendered movie.
pub enum MovieFormat {
    /// Animated GIF
    Gif,
    /// H.264 MP4
    Mp4,
}

/// Writes rendered RGB frames to a movie container.
pub trait MovieWriter {
    /// Writes frames with the given dimensions and playback delay.
    fn write(
        &self,
        path: &Path,
        width: usize,
        height: usize,
        frames: &[Vec<u8>],
        frame_delay_cs: u16,
    ) -> Result<(), Box<dyn Error>>;
}

/// GIF implementation of [`MovieWriter`].
pub struct GifMovieWriter;

/// FFmpeg-backed MP4 implementation of [`MovieWriter`].
pub struct Mp4MovieWriter;

/// Interpolates an RGB color between the nearest color stops.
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

/// Converts normalized intensity into an RGB color using the selected palette.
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

/// Validates wavefunction frames and renders them into shared RGB bitmaps.
///
/// The final row of every bitmap is reserved for a white progress bar. The
/// same rendered bitmaps are passed to both the GIF and MP4 writers.
///
/// Args:
///     psi_frames: A 3D array of complex wavefunction values with shape (t, x, y).
///     options: Options for rendering the movie.
fn render_rgb_frames(
    psi_frames_orig: &Array3<Complex<f64>>,
    options: MovieOptions,
) -> Result<(usize, usize, Vec<Vec<u8>>), Box<dyn Error>> {

    let psi_frames = match options.movie_flow_axis {
        MovieFlowAxis::T => psi_frames_orig.clone(), // No permutation needed for time axis
        MovieFlowAxis::X => psi_frames_orig.clone().permuted_axes([1, 0, 2]),
        MovieFlowAxis::Y => psi_frames_orig.clone().permuted_axes([2, 0, 1]),
    };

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

    let (num_frames, psi_width, psi_height) = psi_frames.dim();

    if psi_width == 0 || psi_height == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "psi frame has zero size").into());
    }

    let width = psi_width
        .checked_mul(options.pixel_size)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "movie width is too large"))?;
    let height = psi_height
        .checked_mul(options.pixel_size)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "movie height is too large"))?;

    let intensity_transform = if options.use_sqrt_intensity {
        |x: f64| x.sqrt()
    } else {
        |x: f64| x
    };

    let mut rgb_frames = Vec::with_capacity(num_frames);
    for (frame_idx, psi) in psi_frames.outer_iter().enumerate() {
        let max_intensity = psi
            .iter()
            .map(|value| value.norm_sqr())
            .fold(0.0_f64, f64::max);
        let max_intensity = if max_intensity <= f64::EPSILON {
            1.0
        } else {
            max_intensity
        };

        let mut rgb = vec![0_u8; width * height * 3];
        for x_idx in 0..psi_width {
            for y_idx in 0..psi_height {
                let intensity = intensity_transform(
                    (psi[(x_idx, y_idx)].norm_sqr() / max_intensity).clamp(0.0, 1.0),
                );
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
        let progress_bar_length = width * (frame_idx + 1) / num_frames;
        for pixel_x in 0..progress_bar_length {
            let index = ((height - 1) * width + pixel_x) * 3;
            rgb[index..index + 3].copy_from_slice(&[255, 255, 255]);
        }
        rgb_frames.push(rgb);
    }

    Ok((width, height, rgb_frames))
}

impl MovieWriter for GifMovieWriter {
    /// Encodes RGB frames as an infinitely looping animated GIF.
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
    /// Streams RGB frames to FFmpeg and encodes them as H.264 MP4.
    ///
    /// The executable is read from the `FFMPEG` environment variable, or
    /// defaults to `ffmpeg` resolved through the process `PATH`.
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

/// Returns the output path with the extension required by `format`.
///
/// The caller must provide a path without an extension so that the selected
/// movie format cannot silently replace a caller-supplied extension.
fn movie_path(path: &Path, format: MovieFormat) -> Result<PathBuf, io::Error> {
    if path.extension().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "movie path must not have an extension",
        ));
    }

    let extension = match format {
        MovieFormat::Gif => "gif",
        MovieFormat::Mp4 => "mp4",
    };
    let mut output_path = path.to_path_buf();
    output_path.set_extension(extension);
    Ok(output_path)
}

/// Renders wavefunction frames and writes them in the selected movie format.
pub fn save_psi_frames_as_movie<P: AsRef<Path>>(
    path: P,
    psi_frames: &Array3<Complex<f64>>,
    options: MovieOptions,
    format: MovieFormat,
) -> Result<(), Box<dyn Error>> {
    let output_path = movie_path(path.as_ref(), format)?;
    let (width, height, frames) = render_rgb_frames(psi_frames, options)?;
    match format {
        MovieFormat::Gif => {
            GifMovieWriter.write(&output_path, width, height, &frames, options.frame_delay_cs)
        }
        MovieFormat::Mp4 => {
            Mp4MovieWriter.write(&output_path, width, height, &frames, options.frame_delay_cs)
        }
    }
}

/// Compatibility wrapper that writes wavefunction frames as a GIF.
pub fn save_psi_frames_as_gif<P: AsRef<Path>>(
    path: P,
    psi_frames: &Array3<Complex<f64>>,
    frame_delay_cs: u16,
    color_map: ColorMap,
    pixel_size: usize,
    movie_flow_axis: MovieFlowAxis,
) -> Result<(), Box<dyn Error>> {
    save_psi_frames_as_movie(
        path,
        psi_frames,
        MovieOptions {
            frame_delay_cs,
            color_map,
            pixel_size,
            use_sqrt_intensity: true,
            movie_flow_axis,
        },
        MovieFormat::Gif,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grayscale_options(pixel_size: usize, use_sqrt_intensity: bool) -> MovieOptions {
        MovieOptions {
            frame_delay_cs: 1,
            color_map: ColorMap::Grayscale,
            pixel_size,
            use_sqrt_intensity,
            movie_flow_axis: MovieFlowAxis::T,
        }
    }

    fn rgb_at(frame: &[u8], width: usize, x: usize, y: usize) -> [u8; 3] {
        let index = (y * width + x) * 3;
        [frame[index], frame[index + 1], frame[index + 2]]
    }

    #[test]
    fn movie_path_uses_format_extension() {
        assert_eq!(
            movie_path(Path::new("output/movie"), MovieFormat::Gif).unwrap(),
            PathBuf::from("output/movie.gif")
        );
        assert_eq!(
            movie_path(Path::new("output/movie"), MovieFormat::Mp4).unwrap(),
            PathBuf::from("output/movie.mp4")
        );
    }

    #[test]
    fn movie_path_rejects_existing_extension() {
        let error = movie_path(Path::new("output/movie.avi"), MovieFormat::Mp4).unwrap_err();
        assert_eq!(error.to_string(), "movie path must not have an extension");
    }

    #[test]
    fn render_rgb_frames_rejects_invalid_input() {
        let frames = Array3::from_elem((1, 2, 2), Complex::new(1.0, 0.0));

        let empty_error = render_rgb_frames(
            &Array3::<Complex<f64>>::zeros((0, 2, 2)),
            grayscale_options(1, true),
        )
        .unwrap_err();
        assert_eq!(empty_error.to_string(), "psi_frames is empty");

        let zero_pixel_error = render_rgb_frames(&frames, grayscale_options(0, true)).unwrap_err();
        assert_eq!(
            zero_pixel_error.to_string(),
            "pixel_size must be greater than 0"
        );
    }

    #[test]
    fn render_rgb_frames_scales_and_orients_wavefunction_pixels() {
        let frames = Array3::from_shape_vec(
            (1, 2, 2),
            vec![
                Complex::new(1.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(0.25, 0.0),
            ],
        )
        .unwrap();

        let (width, height, frames) =
            render_rgb_frames(&frames, grayscale_options(2, true)).unwrap();

        assert_eq!((width, height), (4, 5));
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].len(), width * height * 3);
        assert_eq!(rgb_at(&frames[0], width, 0, 2), [255, 255, 255]);
        assert_eq!(rgb_at(&frames[0], width, 2, 0), [64, 64, 64]);
    }

    #[test]
    fn render_rgb_frames_scales_and_orients_wavefunction_pixels_without_sqrt() {
        let frames = Array3::from_shape_vec(
            (1, 2, 2),
            vec![
                Complex::new(1.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(0.25, 0.0),
            ],
        )
        .unwrap();
        let (width, height, frames) =
            render_rgb_frames(&frames, grayscale_options(2, false)).unwrap();

        assert_eq!((width, height), (4, 5));
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].len(), width * height * 3);
        assert_eq!(rgb_at(&frames[0], width, 0, 2), [255, 255, 255]);
        assert_eq!(rgb_at(&frames[0], width, 2, 0), [16, 16, 16]);
    }

    #[test]
    fn render_rgb_frames_draws_progress_bar_per_frame() {
        let frames = Array3::from_elem((2, 2, 1), Complex::new(1.0, 0.0));

        let (width, height, rendered_frames) =
            render_rgb_frames(&frames, grayscale_options(1, true)).unwrap();
        println!("width: {}, height: {}", width, height);
        println!("rendered_frames: {:?}", rendered_frames);

        assert_eq!((width, height), (2, 2));
        assert_eq!(
            rgb_at(&rendered_frames[0], width, 0, height - 1),
            [255, 255, 255]
        );
        assert_eq!(rgb_at(&rendered_frames[0], width, 1, height - 1), [0, 0, 0]);
        assert_eq!(
            rgb_at(&rendered_frames[1], width, 0, height - 1),
            [255, 255, 255]
        );
        assert_eq!(
            rgb_at(&rendered_frames[1], width, 1, height - 1),
            [255, 255, 255]
        );
    }
}
