use ndarray::Array2;
use num_complex::Complex;
use rustfft::{FftPlanner, num_complex::Complex as RComplex};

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

    println!("Original matrix:\n{orig_a}\n");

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

    println!("FFT (2D, forward):\n{a}\n");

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

    println!("After inverse FFT (reconstructed):\n{a}\n");

    let diff_norm = (&a - &orig_a).mapv(|c| c.norm()).sum();
    println!("Difference norm: {diff_norm}");
}
