use ndarray::{Array2, s};
use num_complex::Complex;
use rustfft::{FftPlanner, num_complex::Complex as RComplex};

fn main() {
    let n = 4;
    let m = 4;

    // 1. Create ndarray matrix
    let mut a = Array2::<Complex<f64>>::zeros((n, m));

    for i in 0..n {
        for j in 0..m {
            a[(i, j)] = Complex::new((i + j) as f64, 0.0);
        }
    }

    println!("Original:\n{a}");

    // 2. Create FFT planner
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(m);

    // 3. FFT each row
    for i in 0..n {
        // Extract row as slice
        let row = a.slice(s![i, ..]);

        // Pack into Vec<rustfft::Complex<f64>>
        let mut buf: Vec<RComplex<f64>> = row
            .iter()
            .map(|c| RComplex::new(c.re, c.im))
            .collect();

        // Run FFT
        fft.process(&mut buf);

        // Write back into ndarray
        for (j, c) in buf.iter().enumerate() {
            a[(i, j)] = Complex::new(c.re, c.im);
        }
    }

    println!("\nFFT along rows:\n{a}");
}