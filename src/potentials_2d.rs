pub fn harmonic_2d(omega_x: f64, omega_y: f64) -> impl Fn(f64, f64) -> f64 {
    // Harmonic potential in 2D: V(x, y) = (omega_x * x)^2 / 2 + (omega_y * y)^2 / 2
    move |x, y| (omega_x * x).powi(2) / 2.0 + (omega_y * y).powi(2) / 2.0
}

