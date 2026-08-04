mod split_operator_2d;
mod wave_functions;
mod utils;

use ndarray::Array2;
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

fn main() {
    let n = 4;
    let m = 6;

    let mut a = Array2::<Complex<f64>>::zeros((n, m));

    for i in 0..n {
        for j in 0..m {
            a[(i, j)] = Complex::new((i + j) as f64, 0.0);
        }
    }
    
    // Clone the original matrix for later comparison.
    let orig_a = a.clone();

    print_matrix_2dp("Original matrix", &orig_a);

    let mut planner = FftPlanner::<f64>::new();
    let fft_rows = planner.plan_fft_forward(m);
    let fft_cols = planner.plan_fft_forward(n);
    let ifft_rows = planner.plan_fft_inverse(m);
    let ifft_cols = planner.plan_fft_inverse(n);

    //
    // Reusable buffer for rows
    //
    let mut row_buf = vec![RComplex::<f64>::new(0.0, 0.0); m];

    //
    // FFT along rows
    //
    for i in 0..n {
        // pack row
        for j in 0..m {
            let c = a[(i, j)];
            row_buf[j] = RComplex::new(c.re, c.im);
        }

        fft_rows.process(&mut row_buf);

        // write back
        for j in 0..m {
            let c = row_buf[j];
            a[(i, j)] = Complex::new(c.re, c.im);
        }
    }

    //
    // Reusable buffer for columns
    //
    let mut col_buf = vec![RComplex::<f64>::new(0.0, 0.0); n];

    //
    // FFT along columns
    //
    for j in 0..m {
        // pack column
        for i in 0..n {
            let c = a[(i, j)];
            col_buf[i] = RComplex::new(c.re, c.im);
        }

        fft_cols.process(&mut col_buf);

        // write back
        for i in 0..n {
            let c = col_buf[i];
            a[(i, j)] = Complex::new(c.re, c.im);
        }
    }

    print_matrix_2dp("FFT (2D, forward)", &a);

    // Inverse FFT along columns
    for j in 0..m {
        for i in 0..n {
            let c = a[(i, j)];
            col_buf[i] = RComplex::new(c.re, c.im);
        }

        ifft_cols.process(&mut col_buf);

        for i in 0..n {
            let c = col_buf[i];
            a[(i, j)] = Complex::new(c.re, c.im);
        }
    }

    // Inverse FFT along rows
    for i in 0..n {
        for j in 0..m {
            let c = a[(i, j)];
            row_buf[j] = RComplex::new(c.re, c.im);
        }

        ifft_rows.process(&mut row_buf);

        for j in 0..m {
            let c = row_buf[j];
            a[(i, j)] = Complex::new(c.re, c.im);
        }
    }

    // rustfft inverse is unnormalized, so divide by total number of samples.
    let scale = 1.0 / (n * m) as f64;
    for i in 0..n {
        for j in 0..m {
            a[(i, j)] *= scale;
        }
    }

    print_matrix_2dp("After inverse FFT (reconstructed)", &a);

    let diff_norm = (&a - &orig_a).mapv(|c| c.norm_sqr()).sum().sqrt();
    println!("Difference L2 norm: {diff_norm}");
}
