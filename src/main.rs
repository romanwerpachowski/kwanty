mod bases;
mod basis_representation;
mod matrix_representation;
mod movie_writer;
mod potentials_1d;
mod potentials_2d;
mod split_operator_1d;
mod split_operator_2d;
mod split_operator_shared;
mod utils;
mod wave_functions;
mod vector_representation;

use clap::{Parser, ValueEnum};
use ndarray::{Array1, Array2, Array3};
use num_complex::Complex;
use std::sync::Arc;
use strum_macros::Display;

#[derive(ValueEnum, Clone, Copy, Display)]
/// Define the available experiments
pub enum Experiment {
    /// Harmonic well potential
    HarmonicWell,
    /// Infinite rectangular well potential
    InfiniteRectangularWell,
    /// Sinai billiard
    SinaiBilliard,
}

/// Define command-line arguments using clap
#[derive(Parser)]
struct Cli {
    /// Experiment name (used for output file naming)
    experiment: Experiment,
    /// Color map to use
    #[arg(short, long, default_value = "viridis")]
    color_map: movie_writer::ColorMap,
    /// Number of time steps
    #[arg(short, long, default_value_t = 1000)]
    n_steps: usize,
    /// Movie flow axis
    #[arg(short, long, default_value = "t")]
    movie_flow_axis: movie_writer::MovieFlowAxis,
}

type InitialWaveFunction = Box<dyn Fn(f64, f64) -> Complex<f64>>;

fn average_position_and_spread(
    psi: &Array2<Complex<f64>>,
    x: &Array1<f64>,
    y: &Array1<f64>,
) -> ((f64, f64), (f64, f64)) {
    let mut total_weight = 0.0;
    let mut weighted_x_sum = 0.0;
    let mut weighted_y_sum = 0.0;

    for i in 0..psi.nrows() {
        for j in 0..psi.ncols() {
            let weight = psi[(i, j)].norm_sqr();
            total_weight += weight;
            weighted_x_sum += weight * x[i];
            weighted_y_sum += weight * y[j];
        }
    }

    if total_weight == 0.0 {
        ((0.0, 0.0), (0.0, 0.0))
    } else {
        let avg_x = weighted_x_sum / total_weight;
        let avg_y = weighted_y_sum / total_weight;
        let mut spread_x = 0.0;
        let mut spread_y = 0.0;
        for i in 0..psi.nrows() {
            for j in 0..psi.ncols() {
                let weight = psi[(i, j)].norm_sqr();
                spread_x += weight * (x[i] - avg_x).powi(2);
                spread_y += weight * (y[j] - avg_y).powi(2);
            }
        }
        spread_x = (spread_x / total_weight).sqrt();
        spread_y = (spread_y / total_weight).sqrt();
        ((avg_x, avg_y), (spread_x, spread_y))
    }
}

fn simulate_and_collect_frames<F>(
    split_operator_cfg: split_operator_2d::SplitOperator2DConfig,
    initial_wave_function: F,
    n_steps: usize,
) -> Array3<Complex<f64>>
where
    F: Fn(f64, f64) -> Complex<f64>,
{
    let n_x = split_operator_cfg.n_x;
    let n_y = split_operator_cfg.n_y;
    let mut split_operator = split_operator_2d::SplitOperator2D::new(split_operator_cfg);
    let mut split_operator_workspace = split_operator.new_workspace();
    let mut psi = Array2::from_shape_fn((n_x, n_y), |(i, j)| {
        initial_wave_function(split_operator.x[i], split_operator.y[j])
    });
    let mut psi_frames_vec = Vec::with_capacity(n_steps + 1);
    psi_frames_vec.push(psi.clone());
    let (initial_avg_pos, initial_spread) =
        average_position_and_spread(&psi, &split_operator.x, &split_operator.y);
    let mut avg_positions = Vec::with_capacity(n_steps + 1);
    avg_positions.push(initial_avg_pos);
    let mut spreads = Vec::with_capacity(n_steps + 1);
    spreads.push(initial_spread);
    for t in 0..n_steps {
        println!("Step {t}");
        split_operator.step(&mut psi, &mut split_operator_workspace);
        psi_frames_vec.push(psi.clone());
        let (avg_pos, spread) =
            average_position_and_spread(&psi, &split_operator.x, &split_operator.y);
        avg_positions.push(avg_pos);
        spreads.push(spread);
    }
    let mut psi_frames = Array3::zeros((n_steps + 1, n_x, n_y));
    for (i, frame) in psi_frames_vec.into_iter().enumerate() {
        psi_frames
            .index_axis_mut(ndarray::Axis(0), i)
            .assign(&frame);
    }
    psi_frames
}

fn harmonic_well() -> (
    split_operator_2d::SplitOperator2DConfig,
    InitialWaveFunction,
) {
    let n_x = 256;
    let n_y = 256;
    let x0 = 0.0;
    let y0 = 5.0;
    let sigma_x = 0.1;
    let sigma_y = 0.1;
    let k_x = 10.0;
    let k_y = 0.0;
    let dt = 0.01;
    let omega_x = 5.0;
    let omega_y = 5.0;
    let potential = Arc::new(potentials_2d::harmonic_2d(omega_x, omega_y));
    let width_x = 20.0;
    let width_y = 20.0;
    let min_x = -10.0;
    let min_y = -10.0;
    let dx = width_x / n_x as f64;
    let dy = width_y / n_y as f64;
    let mass = 1.0;
    let hbar = 1.0;
    let split_operator_cfg = split_operator_2d::SplitOperator2DConfig {
        dt,
        dx,
        dy,
        x_min: min_x,
        y_min: min_y,
        n_x,
        n_y,
        mass,
        hbar,
        potential,
    };
    let initial_wave_function = Box::new(wave_functions::gaussian_2d(
        x0, y0, sigma_x, sigma_y, k_x, k_y,
    ));
    (split_operator_cfg, initial_wave_function)
}

fn infinite_rectangular_well() -> (
    split_operator_2d::SplitOperator2DConfig,
    InitialWaveFunction,
) {
    let n_x = 256;
    let n_y = 256;
    let x0 = 0.0;
    let y0 = 0.0;
    let sigma_x = 0.4;
    let sigma_y = 0.4;
    let k_x = 3.0;
    let k_y = 1.0;
    let dt = 0.01;
    let min_x = -5.0;
    let min_y = -5.0;
    let width_x = 10.0;
    let width_y = 10.0;
    let wall_thickness = 0.25;
    let potential = Arc::new(potentials_2d::rectangular_well_2d(
        min_x + wall_thickness,
        min_x + width_x - wall_thickness,
        min_y + wall_thickness,
        min_y + width_y - wall_thickness,
    ));
    let dx = width_x / n_x as f64;
    let dy = width_y / n_y as f64;
    let mass = 1.0;
    let hbar = 1.0;
    let split_operator_cfg = split_operator_2d::SplitOperator2DConfig {
        dt,
        dx,
        dy,
        x_min: min_x,
        y_min: min_y,
        n_x,
        n_y,
        mass,
        hbar,
        potential,
    };
    let initial_wave_function = Box::new(wave_functions::gaussian_2d(
        x0, y0, sigma_x, sigma_y, k_x, k_y,
    ));
    (split_operator_cfg, initial_wave_function)
}

fn sinai_billiard() -> (
    split_operator_2d::SplitOperator2DConfig,
    InitialWaveFunction,
) {
    let n_x = 256;
    let n_y = 256;
    let x0 = -1.0;
    let y0 = 4.0;
    let sigma_x = 0.2;
    let sigma_y = 0.2;
    let k_x = 2.5;
    let k_y = -1.0;
    let dt = 0.01;
    let min_x = -5.0;
    let min_y = -5.0;
    let width_x = 10.0;
    let width_y = 10.0;
    let wall_thickness = 0.25;
    let radius = 2.0;
    let potential = Arc::new(potentials_2d::sinai_billiard_2d(
        min_x + wall_thickness,
        min_x + width_x - wall_thickness,
        min_y + wall_thickness,
        min_y + width_y - wall_thickness,
        radius,
    ));
    let dx = width_x / n_x as f64;
    let dy = width_y / n_y as f64;
    let mass = 1.0;
    let hbar = 1.0;
    let split_operator_cfg = split_operator_2d::SplitOperator2DConfig {
        dt,
        dx,
        dy,
        x_min: min_x,
        y_min: min_y,
        n_x,
        n_y,
        mass,
        hbar,
        potential,
    };
    let initial_wave_function = Box::new(wave_functions::gaussian_2d(
        x0, y0, sigma_x, sigma_y, k_x, k_y,
    ));
    (split_operator_cfg, initial_wave_function)
}

fn main() {
    let args = Cli::parse();

    let (split_operator_cfg, initial_wave_function) = match args.experiment {
        Experiment::HarmonicWell => harmonic_well(),
        Experiment::InfiniteRectangularWell => infinite_rectangular_well(),
        Experiment::SinaiBilliard => sinai_billiard(),
    };

    let psi_frames_vec =
        simulate_and_collect_frames(split_operator_cfg, initial_wave_function, args.n_steps);
    movie_writer::save_psi_frames_as_movie(
        format!(
            "{experiment}_{flow_axis}",
            experiment = args.experiment.to_string(),
            flow_axis = args.movie_flow_axis.to_string()
        ),
        &psi_frames_vec,
        movie_writer::MovieOptions {
            frame_delay_cs: 4,
            color_map: args.color_map,
            pixel_size: 5,
            use_sqrt_intensity: false,
            movie_flow_axis: args.movie_flow_axis,
        },
        movie_writer::MovieFormat::Mp4,
    )
    .expect("failed to write movie");
}
