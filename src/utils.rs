pub fn integrate_2d<F>(f: &F, x_min: f64, x_max: f64, y_min: f64, y_max: f64, nx: usize, ny: usize) -> f64
where
    F: Fn(f64, f64) -> f64,
    // Simple 2D integral.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integrate_2d_constant_function() {
        let f = |_x: f64, _y: f64| 2.0;
        let result = integrate_2d(&f, 0.0, 3.0, 0.0, 4.0, 100, 100);

        assert!((result - 24.0).abs() < 1e-12);
    }
}

