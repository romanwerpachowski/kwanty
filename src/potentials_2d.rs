pub fn harmonic_2d(omega_x: f64, omega_y: f64) -> impl Fn(f64, f64) -> f64 {
    // Harmonic potential in 2D: V(x, y) = (omega_x * x)^2 / 2 + (omega_y * y)^2 / 2
    move |x, y| (omega_x * x).powi(2) / 2.0 + (omega_y * y).powi(2) / 2.0
}

pub fn rectangular_well_2d(
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> impl Fn(f64, f64) -> f64 {
    // Rectangular well potential in 2D: V(x, y) = 0 inside the well, VERY_BIG_NUMBER outside
    move |x, y| {
        if x >= x_min && x <= x_max && y >= y_min && y <= y_max {
            0.0
        } else {
            1e6 // A large number to represent the "walls" of the well
        }
    }
}

pub fn sinai_billiard_2d(
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    radius: f64,
) -> impl Fn(f64, f64) -> f64 {
    // 1. Rectangular well potential in 2D: V(x, y) = 0 inside the well, VERY_BIG_NUMBER outside
    // 2. Circular obstacle in the center of the well: V(x, y) = VERY_BIG_NUMBER inside the circle
    if (x_max - x_min).abs() < 1.99 * radius || (y_max - y_min).abs() < 1.99 * radius {
        panic!("The rectangular well is too small to fit the circular obstacle.");
    }
    let center_x = (x_min + x_max) / 2.0;
    let center_y = (y_min + y_max) / 2.0;
    let bignum = 1e6; // A large number to represent the "walls" of the well and the circular obstacle
    let radius_squared = radius.powi(2);
    move |x, y| {
        if x >= x_min && x <= x_max && y >= y_min && y <= y_max {
            if (x - center_x).powi(2) + (y - center_y).powi(2) <= radius_squared {
                bignum // A large number to represent the "walls" of the circular obstacle
            } else {
                0.0
            }
        } else {
            bignum // A large number to represent the "walls" of the well
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_harmonic_2d() {
        let omega_x = 1.0;
        let omega_y = 2.0;
        let potential = harmonic_2d(omega_x, omega_y);
        assert_eq!(potential(0.0, 0.0), 0.0);
        assert_eq!(potential(1.0, 0.0), 0.5);
        assert_eq!(potential(0.0, 1.0), 2.0);
        assert_eq!(potential(1.0, 1.0), 2.5);
    }

    #[test]
    fn test_rectangular_well_2d() {
        let x_min = -1.0;
        let x_max = 1.0;
        let y_min = -1.0;
        let y_max = 1.0;
        let potential = rectangular_well_2d(x_min, x_max, y_min, y_max);
        assert_eq!(potential(0.0, 0.0), 0.0);
        assert_eq!(potential(-1.5, 0.0), 1e6);
        assert_eq!(potential(0.0, 1.5), 1e6);
    }

    #[test]
    fn test_sinai_billiard_2d() {
        let x_min = -2.0;
        let x_max = 2.0;
        let y_min = -2.0;
        let y_max = 2.0;
        let radius = 1.0;
        let potential = sinai_billiard_2d(x_min, x_max, y_min, y_max, radius);
        assert_eq!(potential(0.0, 0.0), 1e6); // Inside the circular obstacle
        assert_eq!(potential(1.5, 0.0), 0.0); // Inside the rectangular well but outside the circular obstacle
        assert_eq!(potential(-3.0, 0.0), 1e6); // Outside the rectangular well
    }
}
