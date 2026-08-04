pub fn gaussian_2d(x0: f64, y0: f64, sigma_x: f64, sigma_y: f64) -> impl Fn(f64, f64) -> f64 {
    // Returns a closure that computes the value of a 2D Gaussian wave function at a given point (x, y).
    // NB: The normalization factor is included to ensure that the integral of the SQUARE of the wave function over all space equals 1.
    move |x: f64, y: f64| {
        let exponent = -((x - x0).powi(2) / (4.0 * sigma_x.powi(2)) + (y - y0).powi(2) / (4.0 * sigma_y.powi(2)));
        (1.0 / (2.0 * std::f64::consts::PI * sigma_x * sigma_y).sqrt()) * exponent.exp()
    }
}


#[cfg(test)]
mod tests {
	use super::*;
    use approx::assert_abs_diff_eq;
    use crate::utils::integrate_2d;

    #[test]
    fn wave_function_is_properly_normalized() {
        let wave_function = gaussian_2d(0.0, 0.0, 1.0, 1.0);
        let integral = integrate_2d(&|x, y| wave_function(x, y).powi(2), -10.0, 10.0, -10.0, 10.0, 100, 100);
        assert_abs_diff_eq!(integral, 1.0, epsilon = 1e-6);
    }
}