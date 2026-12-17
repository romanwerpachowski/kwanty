use crate::bases;
use crate::bases::{Bases, Basis};

/// Abstract interface for a basis representation of quantum states and operators.
pub trait BasisRepresentation: Clone {
    /// Returns a reference to the collection of bases for this representation.
    fn get_bases(&self) -> &Bases;

    /// Returns the size of the tensor product basis.
    fn basis_size(&self) -> usize {
        bases::basis_size(&self.get_bases())
    }

    /// Checks if the basis representation is valid.
    fn is_valid(&self) -> bool;

    /// Returns the basis corresponding to a specific degree of freedom, if it exists.
    fn basis_for_dof(&self, dof_index: usize) -> Option<&Basis> {
        self.get_bases().get(&dof_index)
    }

    /// Checks if the basis representation acts on a specific degree of freedom.
    fn acts_on_dof(&self, dof_index: usize) -> bool {
        self.basis_for_dof(dof_index).is_some()
    }

    /// Returns the flat index in the matrix for a given slice of indices corresponding to each basis.
    /// Panics if the number of indices does not match the number of bases or if any index is out of bounds for its corresponding basis.
    /// The flat index is in the [0, basis_size) range.
    /// # Panics
    ///
    /// Panics if the number of indices does not match the number of bases or if any index is out of bounds for its corresponding basis.
    fn flat_index(&self, indices: &[usize]) -> usize {
        bases::flat_index(self.get_bases(), indices)
    }

    /// Decomposes a flat index into an existing slice of indices corresponding to each basis.
    ///
    /// # Arguments
    ///
    /// * `flat_index` - The flat index to decompose.
    /// * `indices` - The mutable slice to store the decomposed indices. Must have the same length as the number of bases.
    fn decompose_flat_index_into(&self, flat_index: usize, indices: &mut [usize]) {
        bases::decompose_flat_index_into(self.get_bases(), flat_index, indices);
    }

    /// Decomposes a flat index into a new vector of indices corresponding to each basis.
    ///
    /// # Arguments
    ///
    /// * `flat_index` - The flat index to decompose.
    ///
    /// # Returns
    ///
    /// A vector of indices corresponding to each basis.
    fn decompose_flat_index(&self, flat_index: usize) -> Vec<usize> {
        bases::decompose_flat_index(self.get_bases(), flat_index)
    }

    /// Expands the basis for a specific degree of freedom, adjusting the matrix accordingly. Pads with zeros.
    /// Modifies self in place.
    ///
    /// # Panics
    ///
    /// Panics if the operator does not act on the specified degree of freedom, if the new start index is greater than the current start index, or if the new size is smaller than the current size.
    fn expand_basis_in_place(&mut self, dof_index: usize, new_start_index: usize, new_size: usize);

    /// Expands the basis for a specific degree of freedom, adjusting the matrix accordingly. Pads with zeros.
    /// Returns a new object with the expanded basis, leaving the original object unchanged.
    ///
    /// # Panics
    ///
    /// Panics if the operator does not act on the specified degree of freedom, if the new start index is greater than the current start index, or if the new size is smaller than the current size.
    fn expand_basis(&self, dof_index: usize, new_start_index: usize, new_size: usize) -> Self {
        let mut new_self = self.clone();
        new_self.expand_basis_in_place(dof_index, new_start_index, new_size);
        new_self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bases::SPIN_HALF_Z_BASIS;

    /// A dummy implementation of the BasisRepresentation trait for testing purposes.
    #[derive(Clone)]
    struct DummyBasisRepresentation {
        bases: Bases,
    }

    impl BasisRepresentation for DummyBasisRepresentation {
        fn get_bases(&self) -> &Bases {
            &self.bases
        }

        fn is_valid(&self) -> bool {
            !self.bases.is_empty()
        }

        fn expand_basis_in_place(&mut self, dof_index: usize, new_start_index: usize, new_size: usize) {
            self.bases.get_mut(&dof_index).unwrap().start_index = new_start_index;
            self.bases.get_mut(&dof_index).unwrap().size = new_size;
        }
    }

    #[test]
    fn test_basis_representation_acts_on_dof() {
        let dummy = DummyBasisRepresentation {
            bases: Bases::from([
                (0, SPIN_HALF_Z_BASIS),
            ]),
        };
        assert!(dummy.acts_on_dof(0));
        assert!(!dummy.acts_on_dof(1));
    }
}