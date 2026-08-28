use num_complex::Complex;

pub fn gaussian_1d(x0: f64, sigma: f64, k: f64) -> impl Fn(f64) -> Complex<f64> {
    // Returns a closure that computes the value of a 1D Gaussian wave function at a given point x.
    // NB: The normalization factor is included to ensure that the integral of the SQUARE of the wave function over all space equals 1.
    move |x: f64| {
        let rel_x = x - x0;
        let exponent = Complex::new(-(rel_x).powi(2) / (4.0 * sigma.powi(2)), k * rel_x);
        Complex::new(
            1.0 / (2.0 * std::f64::consts::PI * sigma * sigma).sqrt().sqrt(),
            0.0,
        ) * exponent.exp()
    }
}

pub fn gaussian_2d(
    x0: f64,
    y0: f64,
    sigma_x: f64,
    sigma_y: f64,
    k_x: f64,
    k_y: f64,
) -> impl Fn(f64, f64) -> Complex<f64> {
    // Returns a closure that computes the value of a 2D Gaussian wave function at a given point (x, y).
    // NB: The normalization factor is included to ensure that the integral of the SQUARE of the wave function over all space equals 1.
    move |x: f64, y: f64| {
        let rel_x = x - x0;
        let rel_y = y - y0;
        let exponent = Complex::new(
            -((rel_x).powi(2) / (4.0 * sigma_x.powi(2))
                + (rel_y).powi(2) / (4.0 * sigma_y.powi(2))),
            k_x * rel_x + k_y * rel_y,
        );
        Complex::new(
            1.0 / (2.0 * std::f64::consts::PI * sigma_x * sigma_y).sqrt(),
            0.0,
        ) * exponent.exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::tests::{integrate_1d, integrate_2d};
    use approx::assert_abs_diff_eq;

    #[test]
    fn gaussian_1d_is_properly_normalized() {
        let wave_function = gaussian_1d(0.0, 1.0, 0.1);
        let integral = integrate_1d(&|x| wave_function(x).norm_sqr(), -10.0, 10.0, 100);
        assert_abs_diff_eq!(integral, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn gaussian_2d_is_properly_normalized() {
        let wave_function = gaussian_2d(0.0, 0.0, 1.0, 1.0, 0.1, -0.1);
        let integral = integrate_2d(
            &|x, y| wave_function(x, y).norm_sqr(),
            -10.0,
            10.0,
            -10.0,
            10.0,
            100,
            100,
        );
        assert_abs_diff_eq!(integral, 1.0, epsilon = 1e-6);
    }
}
