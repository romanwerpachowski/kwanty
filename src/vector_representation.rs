/// Vector representation of a quantum state.
use ndarray::Array1;
use num_complex::Complex;

use crate::bases;


#[derive(Debug, Clone, PartialEq)]
/// Vector representation of a quantum state.
/// NB: doesn't do any automatic validation.
pub struct StateVector {
    /// Bases used for the vector representation. Each basis corresponds to a different degree of freedom.
    /// Degrees of freedom must be unique across the bases and in increasing order of dof_index.
    bases: Bases,
    /// Vector coefficients in the tensor product of the bases.
    matrix: Array1<Complex<f64>>,
}
