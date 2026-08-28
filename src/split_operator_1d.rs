use ndarray::Array1;
use num_complex::Complex;
use rustfft::{Fft, FftPlanner, num_complex::Complex as RComplex};
use std::sync::Arc;
use crate::split_operator_shared::compute_momentum_grid;

#[derive(Clone)]
pub struct SplitOperator1DConfig {
    pub dt: f64,                                 // Time step
    pub dx: f64,                                 // Spatial step
    pub x_min: f64,                              // Minimum x-coordinate
    pub n_x: usize,                              // Number of grid points
    pub mass: f64,                               // Particle mass
    pub hbar: f64,                               // Reduced Planck's constant
    pub potential: Arc<dyn Fn(f64) -> f64>, // Potential function (to be defined later)
}

// Default implementation for SplitOperator1DConfig
impl Default for SplitOperator1DConfig {
    fn default() -> Self {
        Self {
            dt: 0.01,
            dx: 1.0,
            x_min: 0.0,
            n_x: 100,
            mass: 1.0,
            hbar: 1.0,
            potential: Arc::new(|_x| 0.0), // Default to zero potential
        }
    }
}

/// Minimal split-operator state holder.
pub struct SplitOperator1D {
    pub cfg: SplitOperator1DConfig,
    pub x: Array1<f64>,           // Spatial grid
    pub kx: Array1<f64>,          // Momentum space grid
    fft: Arc<dyn Fft<f64>>,      // FFT plan
    ifft: Arc<dyn Fft<f64>>,     // inverse FFT plan
    update_rate: Complex<f64>,   // equal to - dt * i / hbar
}

pub struct SplitOperator1DWorkspace {
    buf: Vec<RComplex<f64>>, // Buffer for FFT
}

impl SplitOperator1D {
    pub fn new(cfg: SplitOperator1DConfig) -> Self {
        let dk_x = 2.0 * std::f64::consts::PI / (cfg.n_x as f64 * cfg.dx);
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(cfg.n_x);
        let ifft = planner.plan_fft_inverse(cfg.n_x);
        Self {
            cfg: cfg.clone(),
            x: Array1::from_iter((0..cfg.n_x).map(|i| cfg.x_min + i as f64 * cfg.dx)),
            kx: compute_momentum_grid(cfg.n_x, dk_x),
            fft: fft,
            ifft: ifft,
            update_rate: Complex::new(0.0, -cfg.dt / cfg.hbar),
        }
    }

    pub fn new_workspace(&self) -> SplitOperator1DWorkspace {
        SplitOperator1DWorkspace {
            buf: vec![RComplex::<f64>::new(0.0, 0.0); self.cfg.n_x],
        }
    }

    fn fft1d_inplace(
        &self,
        psi: &mut Array1<Complex<f64>>,
        workspace: &mut SplitOperator1DWorkspace,
    ) {
        assert_eq!(psi.len(), self.cfg.n_x);

        for i in 0..self.cfg.n_x {
            let c = psi[i];
            workspace.buf[i] = RComplex::new(c.re, c.im);
        }

        self.fft.process(&mut workspace.buf);

        for i in 0..self.cfg.n_x {
            let c = workspace.buf[i];
            psi[i] = Complex::new(c.re, c.im);
        }        
    }

    fn ifft1d_inplace(
        &self,
        psi: &mut Array1<Complex<f64>>,
        workspace: &mut SplitOperator1DWorkspace,
    ) {
        assert_eq!(psi.len(), self.cfg.n_x);

        for i in 0..self.cfg.n_x {
            let c = psi[i];
            workspace.buf[i] = RComplex::new(c.re, c.im);
        }

        self.ifft.process(&mut workspace.buf);

        for i in 0..self.cfg.n_x {
            let c = workspace.buf[i];
            psi[i] = Complex::new(c.re, c.im);
        }

        let scale = 1.0 / self.cfg.n_x as f64;
        for i in 0..self.cfg.n_x {
            psi[i] *= scale;
        }
    }

    /// Placeholder evolution step.
    ///
    /// For now, this is a no-op to keep initialization compile-safe.
    pub fn step(
        &mut self,
        psi: &mut Array1<Complex<f64>>,
        workspace: &mut SplitOperator1DWorkspace,
    ) {
        self.apply_kinetic_energy(psi, workspace);
        self.apply_potential_energy(psi);
    }

    pub fn apply_kinetic_energy(
        &mut self,
        psi: &mut Array1<Complex<f64>>,
        workspace: &mut SplitOperator1DWorkspace,
    ) {
        assert_eq!(psi.len(), self.cfg.n_x);
        // Compute momentum space representation of psi. FFT has exp(-i j k) convention, as required to convert to momentum space.
        self.fft1d_inplace(psi, workspace);
        for i in 0..self.cfg.n_x {
            psi[i] *= (self.update_rate * self.kx[i].powi(2) * self.cfg.hbar * self.cfg.hbar
                / (2.0 * self.cfg.mass))
                .exp();
        }
        // Go back to position space. Inverse FFT has exp(+i j k) convention, as required to convert back to position space.
        self.ifft1d_inplace(psi, workspace);
    }

    pub fn apply_potential_energy(&mut self, psi: &mut Array1<Complex<f64>>) {
        assert_eq!(psi.len(), self.cfg.n_x);
        for i in 0..self.cfg.n_x {
            psi[i] *= (self.update_rate * (self.cfg.potential)(self.x[i])).exp();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn test_config() -> SplitOperator1DConfig {
        SplitOperator1DConfig {
            dt: 0.05,
            dx: 0.5,
            x_min: -1.0,
            n_x: 5,
            mass: 2.0,
            hbar: 1.5,
            potential: Arc::new(|x| x),
        }
    }

    #[test]
    fn default_config_uses_zero_potential() {
        let cfg = SplitOperator1DConfig::default();

        assert_eq!(cfg.dt, 0.01);
        assert_eq!(cfg.dx, 1.0);
        assert_eq!(cfg.n_x, 100);
        assert_eq!(cfg.mass, 1.0);
        assert_eq!(cfg.hbar, 1.0);
        assert_eq!((cfg.potential)(1.0), 0.0);
    }

    #[test]
    fn new_builds_spatial_and_momentum_grids() {
        let cfg = test_config();
        let solver = SplitOperator1D::new(cfg.clone());

        assert_eq!(solver.update_rate, Complex::new(0.0, -cfg.dt / cfg.hbar));
        assert_eq!(solver.x.to_vec(), vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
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
    }

    #[test]
    fn fft_round_trip_restores_input() {
        let solver = SplitOperator1D::new(test_config());
        let mut workspace = solver.new_workspace();
        let mut psi = Array1::from_shape_vec(
            solver.cfg.n_x,
            (0..solver.cfg.n_x)
                .map(|index| Complex::new(index as f64, -(index as f64) * 0.5))
                .collect(),
        )
        .unwrap();
        let original = psi.clone();

        solver.fft1d_inplace(&mut psi, &mut workspace);
        solver.ifft1d_inplace(&mut psi, &mut workspace);

        for (actual, expected) in psi.iter().zip(original.iter()) {
            assert_abs_diff_eq!(actual.re, expected.re, epsilon = 1e-10);
            assert_abs_diff_eq!(actual.im, expected.im, epsilon = 1e-10);
        }
    }

    #[test]
    fn apply_potential_energy_multiplies_pointwise() {
        let mut solver = SplitOperator1D::new(test_config());
        let mut psi = Array1::from_shape_vec(
            solver.cfg.n_x,
            (0..solver.cfg.n_x)
                .map(|index| Complex::new(index as f64 + 1.0, -(index as f64) * 0.25))
                .collect(),
        )
        .unwrap();
        let original = psi.clone();

        solver.apply_potential_energy(&mut psi);

        for i in 0..solver.cfg.n_x {
            let factor = (solver.cfg.potential)(solver.x[i]);
            let expected = original[i] * (factor * solver.update_rate).exp();
            let actual = psi[i];
            assert_abs_diff_eq!(actual.re, expected.re, epsilon = 1e-12);
            assert_abs_diff_eq!(actual.im, expected.im, epsilon = 1e-12);
        }
    }

    #[test]
    fn apply_kinetic_energy_constant_wavefunction_near_zero() {
        let mut solver = SplitOperator1D::new(test_config());
        let mut workspace = solver.new_workspace();
        let mut psi = Array1::from_elem(solver.cfg.n_x, Complex::new(1.0, -0.5));
        let original = psi.clone();

        solver.apply_kinetic_energy(&mut psi, &mut workspace);

        for i in 0..solver.cfg.n_x {
            let actual = psi[i];
            let expected = original[i];
            assert_abs_diff_eq!(actual.re, expected.re, epsilon = 1e-12);
            assert_abs_diff_eq!(actual.im, expected.im, epsilon = 1e-12);
        }
    }
}
