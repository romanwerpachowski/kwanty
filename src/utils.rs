use ndarray::Array2;
use num_complex::Complex;

pub fn print_matrix_2dp(name: &str, mat: &Array2<Complex<f64>>) {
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

#[cfg(test)]
pub mod tests {
    use approx::assert_abs_diff_eq;

    pub fn integrate_1d<F>(f: &F, x_min: f64, x_max: f64, nx: usize) -> f64
    where
        F: Fn(f64) -> f64,
        // Simple 1D integral. Used for testing purposes. Not optimized for performance or accuracy.
    {
        let dx = (x_max - x_min) / nx as f64;

        let mut integral = 0.0;

        for i in 0..nx {
            let x = x_min + (i as f64 + 0.5) * dx;
            integral += f(x);
        }

        integral * dx
    }

    pub fn integrate_2d<F>(
        f: &F,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        nx: usize,
        ny: usize,
    ) -> f64
    where
        F: Fn(f64, f64) -> f64,
        // Simple 2D integral. Used for testing purposes. Not optimized for performance or accuracy.
    {
        let dx = (x_max - x_min) / nx as f64;
        let dy = (y_max - y_min) / ny as f64;

        let mut integral = 0.0;

        for i in 0..nx {
            for j in 0..ny {
                let x = x_min + (i as f64 + 0.5) * dx;
                let y = y_min + (j as f64 + 0.5) * dy;
                integral += f(x, y);
            }
        }

        integral * dx * dy
    }

    #[test]
    fn integrate_1d_constant_function() {
        let f = |_x: f64| 2.0;
        let result = integrate_1d(&f, 0.0, 3.0, 100);

        assert_abs_diff_eq!(result, 6.0, epsilon = 1e-12);
    }

    #[test]
    fn integrate_2d_constant_function() {
        let f = |_x: f64, _y: f64| 2.0;
        let result = integrate_2d(&f, 0.0, 3.0, 0.0, 4.0, 100, 100);

        assert_abs_diff_eq!(result, 24.0, epsilon = 1e-12);
    }
}
