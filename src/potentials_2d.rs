pub fn harmonic_2d(omega_x: f64, omega_y: f64) -> impl Fn(f64, f64) -> f64 {
    // Harmonic potential in 2D: V(x, y) = (omega_x * x)^2 / 2 + (omega_y * y)^2 / 2
    move |x, y| (omega_x * x).powi(2) / 2.0 + (omega_y * y).powi(2) / 2.0
}

pub fn rectangular_well_2d(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> impl Fn(f64, f64) -> f64 {
    // Rectangular well potential in 2D: V(x, y) = 0 inside the well, VERY_BIG_NUMBER outside
    move |x, y| {
        if x >= x_min && x <= x_max && y >= y_min && y <= y_max {
            0.0
        } else {
            1e6 // A large number to represent the "walls" of the well
        }
    }
}
