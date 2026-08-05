mod split_operator_2d;
mod wave_functions;
mod utils;

use ndarray::{Array1, Array2};
use num_complex::Complex;
use rustfft::{FftPlanner, num_complex::Complex as RComplex};

fn print_matrix_2dp(name: &str, mat: &Array2<Complex<f64>>) {
    println!("{name}:");
    for i in 0..mat.nrows() {
        for j in 0..mat.ncols() {
            let c = mat[(i, j)];
            print!("{:>12.2}{:+.2}i ", c.re, c.im);
        }
        println!();
    }
    println!();
}

fn average_position(psi: &Array2<Complex<f64>>, x: &Array1<f64>, y: &Array1<f64>) -> (f64, f64) {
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
        (0.0, 0.0)
    } else {
        (weighted_x_sum / total_weight, weighted_y_sum / total_weight)
    }
}

fn main() {
    let n_x = 1024;
    let n_y = 1024;
    let x0 = 0.0;
    let y0 = 0.0;
    let sigma_x = 1.0;
    let sigma_y = 1.0;
    let k_x = 0.1;
    let k_y = -0.1;
    let dt = 0.01;
    let n_steps = 5;
    let potential = |x: f64, y: f64| 0.5 * (x.powi(2) + y.powi(2)); // Harmonic oscillator potential
    let min_x = -10.0;
    let min_y = -10.0;
    let dx = 20.0 / n_x as f64;
    let dy = 20.0 / n_y as f64;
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
    let psi = Array2::from_shape_fn((n_x, n_y), |(i, j)| {
        initial_wave_function(split_operator.x[i], split_operator.y[j])
    });
    let initial_avg_pos = average_position(&psi, &split_operator.x, &split_operator.y);
    println!("Initial average position: ({:.4}, {:.4})", initial_avg_pos.0, initial_avg_pos.1);
    for t in 0..n_steps {
        println!("Step {t}");
        split_operator.step(&mut psi.clone(), &mut split_operator_workspace);
        let avg_pos = average_position(&psi, &split_operator.x, &split_operator.y);
        println!("Average position after step {t}: ({:.4}, {:.4})", avg_pos.0, avg_pos.1);
    }
}
