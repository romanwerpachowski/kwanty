/// Vector representation of a quantum state.
use ndarray::Array1;
use num_complex::Complex;
use std::collections::BTreeMap;

use crate::bases::{Basis, Bases, SPIN_HALF_Z_BASIS, bases_overlap, decompose_flat_index_into};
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

    /// Computes the tensor product of this state vector with another state vector.
    /// The resulting state vector lives in the combined Hilbert space of both state_vectors (a tensor product of the individual Hilbert spaces).
    /// The resulting state vector will have bases that are the union of the bases of both state vectors.
    /// Panics if there are overlapping basis indices between the two state vectors.
    pub fn tensor_product(&self, other: &StateVector) -> StateVector {
        if bases_overlap(&self.bases, &other.bases) {
            panic!("Bases of the two state_vectors have overlapping degrees of freedom");
        }

        let mut new_bases = self.bases.clone();
        new_bases.extend(other.bases.clone());
        let mut new_state_vector = StateVector::zero(new_bases);

        // Tensor product of vectors x and y has elements given by the formula:
        // (x ⊗ y)_{(i,k)} = x_i * y_k.
        // Here it's more complicated because the bases of the two vectors may not be contiguous in the new vector's basis.
        // We need to map the indices of the new vector's basis to the corresponding indices of the original vectors' bases.

        let self_num_dofs = self.bases.len();
        let other_num_dofs = other.bases.len();
        let total_num_dofs = self_num_dofs + other_num_dofs;
        let mut indices = vec![0; total_num_dofs];
        let mut self_indices = vec![0; self_num_dofs];
        let mut other_indices = vec![0; other_num_dofs];

        // Maps new vector's DOF indices to their positions in the flattened index arrays.
        let mut new_vector_dof_to_pos = BTreeMap::new();
        for (pos, &dof_idx) in new_state_vector.bases.keys().enumerate() {
            new_vector_dof_to_pos.insert(dof_idx, pos);
        }

        // Determine the positions of the original vector's DOFs in the new vector's flattened index arrays.
        let mut self_pos_in_new_vector = vec![0; self_num_dofs];
        let mut other_pos_in_new_vector = vec![0; other_num_dofs];
        for (idx, &dof_idx) in self.bases.keys().enumerate() {
            self_pos_in_new_vector[idx] = *new_vector_dof_to_pos.get(&dof_idx).unwrap();
        }
        for (idx, &dof_idx) in other.bases.keys().enumerate() {
            other_pos_in_new_vector[idx] = *new_vector_dof_to_pos.get(&dof_idx).unwrap();
        }

        for self_flat_index in 0..self.vector.len() {
            self.decompose_flat_index_into(self_flat_index, &mut self_indices[..self_num_dofs]);
            for (idx, &pos) in self_pos_in_new_vector.iter().enumerate() {
                indices[pos] = self_indices[idx];
            }
            for other_flat_index in 0..other.vector.len() {
                other.decompose_flat_index_into(other_flat_index, &mut other_indices[..other_num_dofs]);
                for (idx, &pos) in other_pos_in_new_vector.iter().enumerate() {
                    indices[pos] = other_indices[idx];
                }
                let new_i = new_state_vector.flat_index(&indices);
                new_state_vector.vector[new_i] = self.vector[self_flat_index] * other.vector[other_flat_index];
            }
        }

        assert!(new_state_vector.is_valid());
        new_state_vector
    }

    pub fn spinor(state_index: usize, value_up: Complex<f64>, value_down: Complex<f64>) -> Self {
        let mut bases = Bases::new();
        bases.insert(state_index, SPIN_HALF_Z_BASIS);
        let mut state_vector = Self {
            bases,
            vector: Array1::from(vec![value_up, value_down])
        };
        let norm = (state_vector.vector[0].norm_sqr() + state_vector.vector[1].norm_sqr()).sqrt();
        state_vector.vector[0] /= norm;
        state_vector.vector[1] /= norm;
        state_vector
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bases::BasisType;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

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

    #[test]
    fn test_state_vector_matrix_tensor_product() {
        let x = StateVector::spinor(0, Complex::new(1.0, 0.0), Complex::new(0.0, 0.0));
        let y = StateVector::spinor(1, Complex::new(1.0, 0.0), Complex::new(0.0, 0.0));
        let p = x.tensor_product(&y);
        assert_eq!(p.vector.len(), x.vector.len() * y.vector.len());
        assert_eq!(p.bases.get(&0).unwrap(), x.bases.get(&0).unwrap());
        assert_eq!(p.bases.get(&1).unwrap(), y.bases.get(&1).unwrap());
        for i_x in 0..2 {
            for i_y in 0..2 {
                let k = p.flat_index(&[i_x, i_y]);
                assert_eq!(p.vector[k], x.vector[i_x] * y.vector[i_y]);
            }
        }
        let p2 = y.tensor_product(&x);
        assert_eq!(p2, p);
    }

    #[test]
    fn test_state_vector_matrix_tensor_product_random_elements() {
        let basis_2 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 2,
        };
        let basis_3 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 3,
        };
        let mut rng = StdRng::seed_from_u64(0x4d595df4d0f33173);
        let vector_a = Array1::from_shape_fn(6, |_| {
            Complex::new(rng.gen_range(-1.0_f64..1.0_f64), rng.gen_range(-1.0_f64..1.0_f64))
        });
        let vector_b = Array1::from_shape_fn(2, |_| {
            Complex::new(rng.gen_range(-1.0_f64..1.0_f64), rng.gen_range(-1.0_f64..1.0_f64))
        });
        let state_vector_a = StateVector::new(
            Bases::from([(0, basis_2), (2, basis_3)]),
            vector_a,
        );
        let state_vector_b = StateVector::new(
            Bases::from([(1, basis_2)]),
            vector_b,
        );

        let product = state_vector_a.tensor_product(&state_vector_b);
        for i_p in 0..product.vector.len() {
            let indices_p = product.decompose_flat_index(i_p);
            let i_a = state_vector_a.flat_index(&[indices_p[0], indices_p[2]]);
            let i_b = state_vector_b.flat_index(&[indices_p[1]]);
            assert_eq!(product.vector[i_p], state_vector_a.vector[i_a] * state_vector_b.vector[i_b]);
        }        
    }

    #[test]
    fn test_state_vector_matrix_tensor_product_panics() {
        let x = StateVector::spinor(0, Complex::new(1.0, 0.0), Complex::new(0.0, 0.0));
        let y = StateVector::spinor(0, Complex::new(0.0, 0.0), Complex::new(1.0, 0.0));
        let result = std::panic::catch_unwind(|| {
            x.tensor_product(&y);
        });
        assert!(result.is_err()); // This should panic because both state_vectors act on the same basis.
    }
}