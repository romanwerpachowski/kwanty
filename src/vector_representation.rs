/// Vector representation of a quantum state.
use ndarray::Array1;
use num_complex::Complex;

use crate::bases::{Basis, Bases, decompose_flat_index_into};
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

    fn expand_basis_in_place(&mut self, dof_index: usize, new_start_index: usize, new_size: usize) {
        let maybe_expanded_basis = self.basis_for_dof(dof_index);
        if maybe_expanded_basis.is_none() {
            panic!("State vector does not account for the specified degree of freedom");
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

        let old_basis_size = self.basis_size();
        let old_bases = self.bases.clone();
        let old_bases_len = old_bases.len();
        let old_vector = self.vector.clone();

        *self.bases.get_mut(&dof_index).unwrap() = expanded_basis;
        let new_basis_size = self.basis_size();        
        
        let mut indices = vec![0; old_bases_len];        

        self.vector = Array1::zeros(new_basis_size);
        
        for old_i in 0..old_basis_size {
            decompose_flat_index_into(&old_bases, old_i, &mut indices);            
            let new_i = self.flat_index(&indices);
            self.vector[new_i] = old_vector[old_i];
        }
        assert!(self.is_valid(), "Invalid StateVector after expanding basis");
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

    /// Creates a zero state vector with the specified bases.
    /// The resulting state vector will have all elements set to zero.
    /// Panics if the bases are empty.
    pub fn zero(bases: Bases) -> Self {
        if bases.is_empty() {
            panic!("Bases cannot be empty");
        }
        let basis_size: usize = bases.values().map(|b| b.size).product();
        let vector = Array1::from_elem(basis_size, Complex::new(0.0, 0.0));
        StateVector::new(bases, vector)
    }

    /// Get an element of the state vector at the specified flat index.
    pub fn get_at_flat_index(&self, index: usize) -> Complex<f64> {
        self.vector[index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bases::{BasisType, SPIN_HALF_Z_BASIS};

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

    #[test]
    fn test_state_vector_expand_basis_in_place() {
        let mut bases = Bases::new();
        let old_start_index = 1;
        let old_size = 2;
        bases.insert(0, Basis {
            basis_type: BasisType::Hermitian,
            start_index: old_start_index,
            size: old_size,
        });
        let mut state_vector = StateVector::zero(bases);
        state_vector.vector[0] = 1.0.into();
        state_vector.vector[1] = 2.0.into();
        let new_start_index = 0;
        let new_size = 4;
        let original_state_vector = state_vector.clone();
        state_vector.expand_basis_in_place(0, new_start_index, new_size);
        assert_eq!(state_vector.vector.len(), new_size);
        assert_eq!(state_vector.bases.get(&0).unwrap().start_index, new_start_index);
        assert_eq!(state_vector.bases.get(&0).unwrap().size, new_size);
        println!("Expanded state vector:\n{:?}", state_vector.vector);
        for i in 0..new_size {
            if i >= old_start_index && i < old_start_index + 2 {
                assert_eq!(state_vector.vector[i], original_state_vector.vector[i - old_start_index]);
            } else {
                assert_eq!(state_vector.vector[i], 0.0.into());
            }
        }
    }

    #[test]
    fn test_state_vector_expand_basis_in_place_multiple_bases() {
        let old_size = 2;
        let old_start_index0 = 1;
        let old_start_index1 = 1;
        let base0 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: old_start_index0,
            size: old_size,
        };
        let base1 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: old_start_index1,
            size: old_size,
        };
        let mut bases = Bases::new();
        bases.insert(0, base0);
        bases.insert(1, base1);        
        let mut state_vector = StateVector {
            vector: Array1::ones(old_size * old_size),
            bases,
        };
        let new_start_index0 = 0;
        let new_size0 = 4;
        let new_start_index1 = 1;
        let new_size1 = 3;
        state_vector.expand_basis_in_place(0, new_start_index0, new_size0);
        state_vector.expand_basis_in_place(1, new_start_index1, new_size1);
        assert_eq!(state_vector.vector.len(), new_size0 * new_size1);
        assert_eq!(state_vector.bases.get(&0).unwrap().start_index, new_start_index0);
        assert_eq!(state_vector.bases.get(&1).unwrap().start_index, new_start_index1);
        assert_eq!(state_vector.bases.get(&0).unwrap().size, new_size0);
        assert_eq!(state_vector.bases.get(&1).unwrap().size, new_size1);
        for i0 in new_start_index0..new_start_index0 + new_size0 {
            for i1 in new_start_index1..new_start_index1 + new_size1 {
                let k = state_vector.flat_index(&[i0, i1]);
                if i0 >= old_start_index0 && i0 < old_start_index0 + old_size && i1 >= old_start_index1 && i1 < old_start_index1 + old_size {
                    assert_eq!(state_vector.vector[k], 1.0.into());
                } else {
                    assert_eq!(state_vector.vector[k], 0.0.into());
                }
            }
        }
    }

    #[test]
    fn test_state_vector_get_at_flat_index() {
        let x = StateVector::new(Bases::from([(0, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 2,
        })]),
        Array1::from_vec(vec![Complex::new(0.0, 0.0), Complex::new(2.0, 0.0)]),
        );
        assert_eq!(x.get_at_flat_index(0), Complex::new(0.0, 0.0));
        assert_eq!(x.get_at_flat_index(1), Complex::new(2.0, 0.0));
        // Test out-of-bounds access
        let result = std::panic::catch_unwind(|| x.get_at_flat_index(2));
        assert!(result.is_err());
    }
}