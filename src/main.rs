mod split_operator_2d;
mod wave_functions;
mod utils;
mod gif_export;
mod potentials_2d;

use ndarray::{Array1, Array2};
use num_complex::Complex;
use std::sync::Arc;

fn average_position_and_spread(psi: &Array2<Complex<f64>>, x: &Array1<f64>, y: &Array1<f64>) -> ((f64, f64), (f64, f64)) {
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

fn main_rotating_packet() {
    let n_x = 256;
    let n_y = 256;
    let x0 = 0.0;
    let y0 = 5.0;
    let sigma_x = 0.1;
    let sigma_y = 0.1;
    let k_x = 10.0;
    let k_y = 0.0;
    let dt = 0.01;
    let n_steps = 500;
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
    let initial_wave_function = wave_functions::gaussian_2d(x0, y0, sigma_x, sigma_y, k_x, k_y);
    let mut split_operator = split_operator_2d::SplitOperator2D::new(split_operator_cfg);
    let mut split_operator_workspace = split_operator.new_workspace();
    let mut psi = Array2::from_shape_fn((n_x, n_y), |(i, j)| {
        initial_wave_function(split_operator.x[i], split_operator.y[j])
    });
    let mut psi_frames = Vec::with_capacity(n_steps + 1);
    psi_frames.push(psi.clone());
    let (initial_avg_pos, initial_spread) = average_position_and_spread(&psi, &split_operator.x, &split_operator.y);
    println!("Initial average position: ({:.4}, {:.4})", initial_avg_pos.0, initial_avg_pos.1);
    println!("Initial spread: ({:.4}, {:.4})", initial_spread.0, initial_spread.1);
    for t in 0..n_steps {
        println!("Step {t}");
        split_operator.step(&mut psi, &mut split_operator_workspace);
        psi_frames.push(psi.clone());
        let (avg_pos, spread) = average_position_and_spread(&psi, &split_operator.x, &split_operator.y);
        println!("Average position after step {t}: ({:.4}, {:.4})", avg_pos.0, avg_pos.1);
        println!("Spread after step {t}: ({:.4}, {:.4})", spread.0, spread.1);  
    }

    gif_export::save_psi_frames_as_gif(
        "psi_evolution.gif",
        &psi_frames,
        4,
        gif_export::ColorMap::Viridis,
    )
        .expect("failed to write psi_evolution.gif");
}

fn main() {
    main_rotating_packet();
}