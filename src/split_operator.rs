use ndarray::Array2;
use num_complex::Complex;

/// Simulation parameters for the split-operator method.
#[derive(Debug, Clone, Copy)]
pub struct SplitOperatorConfig {
	pub dt: f64,
	pub dx: f64,
	pub mass: f64,
	pub hbar: f64,
}

impl Default for SplitOperatorConfig {
	fn default() -> Self {
		Self {
			dt: 0.01,
			dx: 1.0,
			mass: 1.0,
			hbar: 1.0,
		}
	}
}

/// Minimal split-operator state holder.
#[derive(Debug, Clone)]
pub struct SplitOperator {
	pub cfg: SplitOperatorConfig,
}

impl SplitOperator {
	pub fn new(cfg: SplitOperatorConfig) -> Self {
		Self { cfg }
	}

	/// Placeholder evolution step.
	///
	/// For now, this is a no-op to keep initialization compile-safe.
	pub fn step(&self, psi: &mut Array2<Complex<f64>>) {
		let _ = psi;
	}
}

