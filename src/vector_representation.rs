/// Vector representation of a quantum state.
use ndarray::Array1;
use num_complex::Complex;

use crate::bases::Bases;
use crate::bases;
use crate::basis_representation::BasisRepresentation;


#[derive(Debug, Clone, PartialEq)]
/// Vector representation of a quantum state.
/// NB: doesn't do any automatic validation.
pub struct StateVector {
    /// Bases used for the vector representation. Each basis corresponds to a different degree of freedom.
    /// Degrees of freedom must be unique across the bases and in increasing order of dof_index.
    bases: Bases,
    /// Vector coefficients in the tensor product of the bases.
    vector: Array1<Complex<f64>>,
}

impl BasisRepresentation for StateVector {
    fn basis_size(&self) -> usize {
        bases::basis_size(&self.bases)
    }

    fn is_valid(&self) -> bool {
        !self.bases.is_empty() && self.vector.len() == self.bases.values().map(|b| b.size).product()
    }
}

impl StateVector {
    /// Creates a new state vector with the specified bases and vector.
    /// Panics if the resulting state vector is not valid.
    pub fn new(bases: Bases, vector: Array1<Complex<f64>>) -> Self {
        let state_vector = StateVector {
            bases,
            vector,
        };
        if !state_vector.is_valid() {
            panic!("Invalid StateVector");
        }
        state_vector
    }
}
