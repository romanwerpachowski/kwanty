pub fn harmonic_1d(omega: f64) -> impl Fn(f64) -> f64 {
    // Harmonic potential in 1D: V(x) = (omega * x)^2 / 2
    move |x| (omega * x).powi(2) / 2.0
}

pub fn rectangular_well_1d(x_min: f64, x_max: f64) -> impl Fn(f64) -> f64 {
    // Rectangular well potential in 1D: V(x) = 0 inside the well, VERY_BIG_NUMBER outside
    move |x| {
        if x >= x_min && x <= x_max {
            0.0
        } else {
            1e6 // A large number to represent the "walls" of the well
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_harmonic_1d() {
        let omega = 1.0;
        let potential = harmonic_1d(omega);
        assert_eq!(potential(0.0), 0.0);
        assert_eq!(potential(1.0), 0.5);
        assert_eq!(potential(-1.0), 0.5);
    }

    #[test]
    fn test_rectangular_well_1d() {
        let x_min = -1.0;
        let x_max = 1.0;
        let potential = rectangular_well_1d(x_min, x_max);
        assert_eq!(potential(0.0), 0.0);
        assert_eq!(potential(-1.5), 1e6);
        assert_eq!(potential(1.5), 1e6);
    }
}
