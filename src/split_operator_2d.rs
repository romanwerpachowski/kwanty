use ndarray::{Array1, Array2};
use num_complex::Complex;
use rustfft::{Fft, FftPlanner, num_complex::Complex as RComplex};
use std::sync::Arc;

#[derive(Clone)]
pub struct SplitOperator2DConfig {
    pub dt: f64,                                 // Time step
    pub dx: f64,                                 // Spatial step in x-direction
    pub dy: f64,                                 // Spatial step in y-direction
    pub x_min: f64,                              // Minimum x-coordinate
    pub y_min: f64,                              // Minimum y-coordinate
    pub n_x: usize,                              // Number of grid points in the x-direction
    pub n_y: usize,                              // Number of grid points in the y-direction
    pub mass: f64,                               // Particle mass
    pub hbar: f64,                               // Reduced Planck's constant
    pub potential: Arc<dyn Fn(f64, f64) -> f64>, // Potential function (to be defined later)
}

// Default implementation for SplitOperator2DConfig
impl Default for SplitOperator2DConfig {
    fn default() -> Self {
        Self {
            dt: 0.01,
            dx: 1.0,
            dy: 1.0,
            x_min: 0.0,
            y_min: 0.0,
            n_x: 100,
            n_y: 100,
            mass: 1.0,
            hbar: 1.0,
            potential: Arc::new(|_x, _y| 0.0), // Default to zero potential
        }
    }
}

/// Minimal split-operator state holder.
pub struct SplitOperator2D {
    pub cfg: SplitOperator2DConfig,
    pub x: Array1<f64>,           // Spatial grid in x-direction
    pub y: Array1<f64>,           // Spatial grid in y-direction
    pub kx: Array1<f64>,          // Momentum space grid in x-direction
    pub ky: Array1<f64>,          // Momentum space grid in y-direction
    fft_rows: Arc<dyn Fft<f64>>,  // FFT plan for rows
    fft_cols: Arc<dyn Fft<f64>>,  // FFT plan for columns
    ifft_rows: Arc<dyn Fft<f64>>, // inverse FFT plan for rows
    ifft_cols: Arc<dyn Fft<f64>>, // inverse FFT plan for columns
    update_rate: Complex<f64>,    // equal to - dt * i / hbar
}

pub struct SplitOperator2DWorkspace {
    row_buf: Vec<RComplex<f64>>, // Buffer for FFT along rows
    col_buf: Vec<RComplex<f64>>, // Buffer for FFT along columns
}

fn compute_momentum_grid(n: usize, dk: f64) -> Array1<f64> {
    let mut k = Array1::<f64>::zeros(n);
    let half_n = n / 2;
    for i in 0..n {
        if i <= half_n {
            k[i] = i as f64 * dk;
        } else {
            k[i] = (i as f64 - n as f64) * dk;
        }
    }
    k
}

impl SplitOperator2D {
    pub fn new(cfg: SplitOperator2DConfig) -> Self {
        let dk_x = 2.0 * std::f64::consts::PI / (cfg.n_x as f64 * cfg.dx);
        let dk_y = 2.0 * std::f64::consts::PI / (cfg.n_y as f64 * cfg.dy);
        let mut planner = FftPlanner::<f64>::new();
        let fft_rows = planner.plan_fft_forward(cfg.n_y);
        let fft_cols = planner.plan_fft_forward(cfg.n_x);
        let ifft_rows = planner.plan_fft_inverse(cfg.n_y);
        let ifft_cols = planner.plan_fft_inverse(cfg.n_x);
        Self {
            cfg: cfg.clone(),
            x: Array1::from_iter((0..cfg.n_x).map(|i| cfg.x_min + i as f64 * cfg.dx)),
            y: Array1::from_iter((0..cfg.n_y).map(|j| cfg.y_min + j as f64 * cfg.dy)),
            kx: compute_momentum_grid(cfg.n_x, dk_x),
            ky: compute_momentum_grid(cfg.n_y, dk_y),
            fft_rows: fft_rows,
            fft_cols: fft_cols,
            ifft_rows: ifft_rows,
            ifft_cols: ifft_cols,
            update_rate: Complex::new(0.0, -cfg.dt / cfg.hbar),
        }
    }

    pub fn new_workspace(&self) -> SplitOperator2DWorkspace {
        SplitOperator2DWorkspace {
            row_buf: vec![RComplex::<f64>::new(0.0, 0.0); self.cfg.n_y],
            col_buf: vec![RComplex::<f64>::new(0.0, 0.0); self.cfg.n_x],
        }
    }

    fn fft2d_inplace(
        &self,
        psi: &mut Array2<Complex<f64>>,
        workspace: &mut SplitOperator2DWorkspace,
    ) {
        assert_eq!(psi.shape(), &[self.cfg.n_x, self.cfg.n_y]);

        for i in 0..self.cfg.n_x {
            for j in 0..self.cfg.n_y {
                let c = psi[(i, j)];
                workspace.row_buf[j] = RComplex::new(c.re, c.im);
            }

            self.fft_rows.process(&mut workspace.row_buf);

            for j in 0..self.cfg.n_y {
                let c = workspace.row_buf[j];
                psi[(i, j)] = Complex::new(c.re, c.im);
            }
        }

        for j in 0..self.cfg.n_y {
            for i in 0..self.cfg.n_x {
                let c = psi[(i, j)];
                workspace.col_buf[i] = RComplex::new(c.re, c.im);
            }

            self.fft_cols.process(&mut workspace.col_buf);

            for i in 0..self.cfg.n_x {
                let c = workspace.col_buf[i];
                psi[(i, j)] = Complex::new(c.re, c.im);
            }
        }
    }

    fn ifft2d_inplace(
        &self,
        psi: &mut Array2<Complex<f64>>,
        workspace: &mut SplitOperator2DWorkspace,
    ) {
        assert_eq!(psi.shape(), &[self.cfg.n_x, self.cfg.n_y]);

        for j in 0..self.cfg.n_y {
            for i in 0..self.cfg.n_x {
                let c = psi[(i, j)];
                workspace.col_buf[i] = RComplex::new(c.re, c.im);
            }

            self.ifft_cols.process(&mut workspace.col_buf);

            for i in 0..self.cfg.n_x {
                let c = workspace.col_buf[i];
                psi[(i, j)] = Complex::new(c.re, c.im);
            }
        }

        for i in 0..self.cfg.n_x {
            for j in 0..self.cfg.n_y {
                let c = psi[(i, j)];
                workspace.row_buf[j] = RComplex::new(c.re, c.im);
            }

            self.ifft_rows.process(&mut workspace.row_buf);

            for j in 0..self.cfg.n_y {
                let c = workspace.row_buf[j];
                psi[(i, j)] = Complex::new(c.re, c.im);
            }
        }

        let scale = 1.0 / (self.cfg.n_x * self.cfg.n_y) as f64;
        for i in 0..self.cfg.n_x {
            for j in 0..self.cfg.n_y {
                psi[(i, j)] *= scale;
            }
        }
    }

    /// Placeholder evolution step.
    ///
    /// For now, this is a no-op to keep initialization compile-safe.
    pub fn step(
        &mut self,
        psi: &mut Array2<Complex<f64>>,
        workspace: &mut SplitOperator2DWorkspace,
    ) {
        self.apply_kinetic_energy(psi, workspace);
        self.apply_potential_energy(psi);
    }

    pub fn apply_kinetic_energy(
        &mut self,
        psi: &mut Array2<Complex<f64>>,
        workspace: &mut SplitOperator2DWorkspace,
    ) {
        assert_eq!(psi.shape(), &[self.cfg.n_x, self.cfg.n_y]);
        // Compute momentum space representation of psi. FFT has exp(-i j k) convention, as required to convert to momentum space.
        self.fft2d_inplace(psi, workspace);
        for i in 0..self.cfg.n_x {
            for j in 0..self.cfg.n_y {
                psi[(i, j)] *= (self.update_rate
                    * (self.kx[i].powi(2) + self.ky[j].powi(2))
                    * self.cfg.hbar
                    * self.cfg.hbar
                    / (2.0 * self.cfg.mass))
                    .exp();
            }
        }
        // Go back to position space. Inverse FFT has exp(+i j k) convention, as required to convert back to position space.
        self.ifft2d_inplace(psi, workspace);
    }

    pub fn apply_potential_energy(&mut self, psi: &mut Array2<Complex<f64>>) {
        assert_eq!(psi.shape(), &[self.cfg.n_x, self.cfg.n_y]);
        for i in 0..self.cfg.n_x {
            for j in 0..self.cfg.n_y {
                psi[(i, j)] *=
                    (self.update_rate * (self.cfg.potential)(self.x[i], self.y[j])).exp();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn test_config() -> SplitOperator2DConfig {
        SplitOperator2DConfig {
            dt: 0.05,
            dx: 0.5,
            dy: 0.25,
            x_min: -1.0,
            y_min: 2.0,
            n_x: 5,
            n_y: 6,
            mass: 2.0,
            hbar: 1.5,
            potential: Arc::new(|x, y| x + y),
        }
    }

    #[test]
    fn default_config_uses_zero_potential() {
        let cfg = SplitOperator2DConfig::default();

        assert_eq!(cfg.dt, 0.01);
        assert_eq!(cfg.dx, 1.0);
        assert_eq!(cfg.dy, 1.0);
        assert_eq!(cfg.x_min, 0.0);
        assert_eq!(cfg.y_min, 0.0);
        assert_eq!(cfg.n_x, 100);
        assert_eq!(cfg.n_y, 100);
        assert_eq!(cfg.mass, 1.0);
        assert_eq!(cfg.hbar, 1.0);
        assert_eq!((cfg.potential)(1.0, 2.0), 0.0);
    }

    #[test]
    fn new_builds_spatial_and_momentum_grids() {
        let cfg = test_config();
        let solver = SplitOperator2D::new(cfg.clone());

        assert_eq!(solver.update_rate, Complex::new(0.0, -cfg.dt / cfg.hbar));
        assert_eq!(solver.x.to_vec(), vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
        assert_eq!(solver.y.to_vec(), vec![2.0, 2.25, 2.5, 2.75, 3.0, 3.25]);
        assert_eq!(
            solver.kx.to_vec(),
            vec![
                0.0,
                0.8 * std::f64::consts::PI,
                1.6 * std::f64::consts::PI,
                -1.6 * std::f64::consts::PI,
                -0.8 * std::f64::consts::PI
            ]
        );
        assert_eq!(
            solver.ky.to_vec(),
            vec![
                0.0,
                2.0 * std::f64::consts::PI / 1.5,
                4.0 * std::f64::consts::PI / 1.5,
                6.0 * std::f64::consts::PI / 1.5,
                -4.0 * std::f64::consts::PI / 1.5,
                -2.0 * std::f64::consts::PI / 1.5,
            ]
        );
    }

    #[test]
    fn fft_round_trip_restores_input() {
        let solver = SplitOperator2D::new(test_config());
        let mut workspace = solver.new_workspace();
        let mut psi = Array2::from_shape_vec(
            (solver.cfg.n_x, solver.cfg.n_y),
            (0..solver.cfg.n_x * solver.cfg.n_y)
                .map(|index| Complex::new(index as f64, -(index as f64) * 0.5))
                .collect(),
        )
        .unwrap();
        let original = psi.clone();

        solver.fft2d_inplace(&mut psi, &mut workspace);
        solver.ifft2d_inplace(&mut psi, &mut workspace);

        for (actual, expected) in psi.iter().zip(original.iter()) {
            assert_abs_diff_eq!(actual.re, expected.re, epsilon = 1e-10);
            assert_abs_diff_eq!(actual.im, expected.im, epsilon = 1e-10);
        }
    }

    #[test]
    fn apply_potential_energy_multiplies_pointwise() {
        let mut solver = SplitOperator2D::new(test_config());
        let mut psi = Array2::from_shape_vec(
            (solver.cfg.n_x, solver.cfg.n_y),
            (0..solver.cfg.n_x * solver.cfg.n_y)
                .map(|index| Complex::new(index as f64 + 1.0, -(index as f64) * 0.25))
                .collect(),
        )
        .unwrap();
        let original = psi.clone();

        solver.apply_potential_energy(&mut psi);

        for i in 0..solver.cfg.n_x {
            for j in 0..solver.cfg.n_y {
                let factor = (solver.cfg.potential)(solver.x[i], solver.y[j]);
                let expected = original[(i, j)] * (factor * solver.update_rate).exp();
                let actual = psi[(i, j)];
                assert_abs_diff_eq!(actual.re, expected.re, epsilon = 1e-12);
                assert_abs_diff_eq!(actual.im, expected.im, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn apply_kinetic_energy_constant_wavefunction_near_zero() {
        let mut solver = SplitOperator2D::new(test_config());
        let mut workspace = solver.new_workspace();
        let mut psi = Array2::from_elem((solver.cfg.n_x, solver.cfg.n_y), Complex::new(1.0, -0.5));
        let original = psi.clone();

        solver.apply_kinetic_energy(&mut psi, &mut workspace);

        for i in 0..solver.cfg.n_x {
            for j in 0..solver.cfg.n_y {
                let actual = psi[(i, j)];
                let expected = original[(i, j)];
                assert_abs_diff_eq!(actual.re, expected.re, epsilon = 1e-12);
                assert_abs_diff_eq!(actual.im, expected.im, epsilon = 1e-12);
            }
        }
    }
}
