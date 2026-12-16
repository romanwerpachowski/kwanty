/// Vector representation of a quantum state.
use ndarray::Array1;
use num_complex::Complex;

use crate::bases;
use crate::bases::{Bases, Basis};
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
    fn get_bases(&self) -> &Bases {
        &self.bases
    }

    fn is_valid(&self) -> bool {
        !self.bases.is_empty() && self.vector.len() == self.bases.values().map(|b| b.size).product()
    }

    fn expand_basis(&self, dof_index: usize, new_start_index: usize, new_size: usize) -> StateVector {
        let maybe_expanded_basis = self.basis_for_dof(dof_index);
        if maybe_expanded_basis.is_none() {
            panic!("Operator does not act on the specified degree of freedom");
        }
        let expanded_basis = maybe_expanded_basis.unwrap();
        if new_start_index > expanded_basis.start_index {
            panic!("New start index cannot be greater than the current start index");
        }
        if new_size < expanded_basis.size {
            panic!("New size cannot be smaller than the current size");
        }
        let expanded_basis = Basis {
            basis_type: expanded_basis.basis_type,
            start_index: new_start_index,
            size: new_size,
        };
        let mut new_bases = self.bases.clone();
        *new_bases.get_mut(&dof_index).unwrap() = expanded_basis;
        let new_basis_size = new_bases.values().map(|b| b.size).product::<usize>();
        let new_vector = Array1::zeros(new_basis_size);
        let old_vector_basis_size = self.basis_size();
        let mut indices = vec![0; self.bases.len()];
        let mut new_state_vector = StateVector::new(new_bases, new_vector);
        for i in 0..old_vector_basis_size {
            self.decompose_flat_index_into(i, &mut indices);
            let new_i = new_state_vector.flat_index(&indices);
            new_state_vector.vector[new_i] = self.vector[i];
        }
        new_state_vector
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bases::SPIN_HALF_Z_BASIS;

    #[test]
    fn test_state_vector_get_bases() {
        let mut state_vector = StateVector::new(
            Bases::from([(0, SPIN_HALF_Z_BASIS)]),
            Array1::zeros(SPIN_HALF_Z_BASIS.size),
        );
        state_vector.bases.insert(1, SPIN_HALF_Z_BASIS);
        assert_eq!(state_vector.get_bases(), &state_vector.bases);
    }

    #[test]
    fn test_state_vector_is_valid() {
        let state_vector = StateVector::new(
            Bases::from([(0, SPIN_HALF_Z_BASIS)]),
            Array1::zeros(SPIN_HALF_Z_BASIS.size),
        );
        assert!(state_vector.is_valid());

        let mut invalid_state_vector = StateVector::new(
            Bases::from([(0, SPIN_HALF_Z_BASIS)]),
            Array1::zeros(SPIN_HALF_Z_BASIS.size),
        );
        invalid_state_vector.vector = Array1::zeros(3);
        assert!(!invalid_state_vector.is_valid());
    }

    // TODO: test expand_basis for StateVector
}