/// Represents operator bases.
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Defines the type of basis used for quantum states.
pub enum BasisType {
    /// Spin 1/2 along Z direction
    SpinHalfZ,
    /// Hermitian polynomials
    Hermitian,
}


#[derive(Debug, Copy, Clone, PartialEq, Eq)]
/// Represents a basis for quantum states.
pub struct Basis {
    /// Type of basis.
    pub basis_type: BasisType,
    /// Index of the first state vector in this basis.
    pub start_index: usize,
    /// Size of the basis (number of states).
    pub size: usize,
}

impl Basis {
    /// Last index of the state vector in this basis (exclusive).
    pub fn end_index(&self) -> usize {
        self.start_index + self.size
    }

    /// Checks if two bases are compatible (i.e., they have the same basis type).
    pub fn compatible_with(&self, other: &Basis) -> bool {
        self.basis_type == other.basis_type
    }

    /// Checks if this basis is a subset of another basis (i.e., they are compatible and this basis is contained within the other).
    pub fn is_subset_of(&self, other: &Basis) -> bool {
        self.compatible_with(other) && self.start_index >= other.start_index && self.end_index() <= other.end_index()
    }

    /// Merges this basis with another compatible basis, extending the range to cover both.
    /// Panics if the bases are not compatible.
    pub fn merge_with(&self, other: &Basis) -> Basis {
        if !self.compatible_with(other) {
            panic!("Incompatible bases cannot be merged");
        }
        let start_index = self.start_index.min(other.start_index);
        let end_index = self.end_index().max(other.end_index());
        Basis {
            basis_type: self.basis_type,
            start_index,
            size: end_index - start_index,
        }
    }
}

/// Tensor product of multiple bases, indexed by their degree of freedom.
pub type Bases = BTreeMap<usize, Basis>;


/// Returns the size of the tensor product basis.
pub fn basis_size(bases: &Bases) -> usize {
    bases.values().map(|b| b.size).product()
}


/// Returns the flat index in the matrix for a given slice of indices corresponding to each basis.
/// Panics if the number of indices does not match the number of bases or if any index is out of bounds for its corresponding basis.
/// The flat index is in the [0, basis_size) range.
/// # Panics
///
/// Panics if the number of indices does not match the number of bases or if any index is out of bounds for its corresponding basis.
pub fn flat_index(bases: &Bases, indices: &[usize]) -> usize {
    if indices.len() != bases.len() {
        panic!("Number of indices does not match the number of bases");
    }
    let mut flat_index = 0;
    let mut stride = 1;
    for (i, (_key, basis)) in bases.iter().rev().enumerate() {
        let idx = indices[bases.len() - 1 - i];
        if idx < basis.start_index || idx >= basis.end_index() {
            panic!("Index out of bounds for basis");
        }
        flat_index += (idx - basis.start_index) * stride;
        stride *= basis.size;
    }
    flat_index
}


/// Decomposes a flat index into an existing slice of indices corresponding to each basis.
///
/// # Arguments
///
/// * `flat_index` - The flat index to decompose.
/// * `indices` - The mutable slice to store the decomposed indices. Must have the same length as the number of bases.
pub fn decompose_flat_index_into(bases: &Bases, flat_index: usize, indices: &mut [usize]) {
    if indices.len() != bases.len() {
        panic!("Number of indices does not match the number of bases");
    }
    let mut remainder = flat_index;
    let n = bases.len() - 1;
    for (i, (_key, basis)) in bases.iter().rev().enumerate() {
        let idx = remainder % basis.size;
        indices[n - i] = idx + basis.start_index;
        remainder /= basis.size;
    }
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
pub fn decompose_flat_index(bases: &Bases, flat_index: usize) -> Vec<usize> {
    let mut indices = vec![0; bases.len()];
    decompose_flat_index_into(bases, flat_index, &mut indices);
    indices
}


/// Checks if all degrees of freedom in `bases` are present in `other` and if the bases in `bases` are subsets of the corresponding bases in `other`.
/// Returns `true` or `false`.
pub fn are_subset_of(bases: &Bases, other: &Bases) -> bool {
    for (dof_idx, basis) in bases.iter() {
        if let Some(other_basis) = other.get(dof_idx) {
            if !basis.is_subset_of(other_basis) {
                return false;
            }
        } else {
            // Degree of freedom not found in the other set of bases.
            return false;
        }
    }
    true
}

/// Returns a vector of degrees of freedom that are common to both sets of bases.
///
/// # Arguments
///
/// * `bases` - The first set of bases.
/// * `other` - The second set of bases.
pub fn common_degrees_of_freedom(bases: &Bases, other: &Bases) -> Vec<usize> {
    bases.keys().filter(|k| other.contains_key(k)).cloned().collect()
}


/// Returns two vectors of degrees of freedom that are unique to each set of bases.
///
/// # Arguments
///
/// * `bases` - The first set of bases.
/// * `other` - The second set of bases.
pub fn unique_degrees_of_freedom(bases: &Bases, other: &Bases) -> (Vec<usize>, Vec<usize>) {
    let unique_to_bases = bases.keys().filter(|k| !other.contains_key(k)).cloned().collect();
    let unique_to_other = other.keys().filter(|k| !bases.contains_key(k)).cloned().collect();
    (unique_to_bases, unique_to_other)
}

/// Checks if there is any overlapping degree of freedom between two sets of bases.
pub fn bases_overlap(bases: &Bases, other: &Bases) -> bool {
    bases.keys().any(|k| other.contains_key(k))
}

/// Joins two sets of bases.
/// In case of overlapping degrees of freedom, check for basis compatibility and merge ranges of base indices.
/// Panics if there is an overlapping degree of freedom with incompatible bases.
pub fn common_base(bases: &Bases, other: &Bases) -> Bases {
    let common_dofs = common_degrees_of_freedom(bases, other);
    let (unique_to_bases, unique_to_other) = unique_degrees_of_freedom(bases, other);

    let mut joined = Bases::new();

    for dof_idx in common_dofs {
        let basis_a = bases.get(&dof_idx).unwrap();
        let basis_b = other.get(&dof_idx).unwrap();
        joined.insert(dof_idx, basis_a.merge_with(basis_b)); // panics if not compatible
    }

    for dof_idx in unique_to_bases {
        joined.insert(dof_idx, bases.get(&dof_idx).unwrap().clone());
    }

    for dof_idx in unique_to_other {
        joined.insert(dof_idx, other.get(&dof_idx).unwrap().clone());
    }

    joined
}


/// Spin-half Z basis.
pub static SPIN_HALF_Z_BASIS: Basis = Basis {
    basis_type: BasisType::SpinHalfZ,
    start_index: 0,
    size: 2,
};


#[cfg(test)]
mod tests {
    use super::*;

    fn spin_half_basis(dof_index: usize) -> Bases {
        Bases::from([(dof_index, SPIN_HALF_Z_BASIS)])
    }

    #[test]
    fn test_basis_size() {
        let bases = Bases::from([
            (0, SPIN_HALF_Z_BASIS),
            (1, SPIN_HALF_Z_BASIS),
        ]);
        assert_eq!(basis_size(&bases), 4);
    }

    #[test]
    fn test_are_subset_of_missing_degree_of_freedom() {
        let bases = Bases::from([
            (0, SPIN_HALF_Z_BASIS),
            (1, SPIN_HALF_Z_BASIS),
        ]);
        let other = spin_half_basis(0);

        assert!(!are_subset_of(&bases, &other));
    }

    #[test]
    fn test_are_subset_of_basis_not_contained_in_other() {
        let bases = Bases::from([(
            0,
            Basis {
                basis_type: BasisType::Hermitian,
                start_index: 0,
                size: 4,
            },
        )]);
        let other = spin_half_basis(0);

        assert!(!are_subset_of(&bases, &other));
    }

    #[test]
    fn test_are_subset_of_when_contained() {
        let bases = Bases::from([(
            0,
            Basis {
                basis_type: BasisType::Hermitian,
                start_index: 1,
                size: 2,
            },
        )]);
        let other = Bases::from([(
            0,
            Basis {
                basis_type: BasisType::Hermitian,
                start_index: 0,
                size: 4,
            },
        )]);

        assert!(are_subset_of(&bases, &other));
    }

    #[test]
    fn test_end_index() {
        let basis = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        };
        assert_eq!(basis.end_index(), 2);
    }

    #[test]
    fn test_basis_is_compatible_with() {
        let basis1 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        };
        let basis2 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 2,
            size: 2,
        };
        let basis3 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: 4,
            size: 2,
        };
        let basis4 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 6,
            size: 2,
        };

        assert!(basis1.compatible_with(&basis2));
        assert!(!basis1.compatible_with(&basis3));
        assert!(basis1.compatible_with(&basis4));
    }

    #[test]
    fn test_basis_is_subset_of() {
        let basis1 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        };
        let basis2 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 4,
        };
        let basis3 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 2,
            size: 2,
        };
        let basis4 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        };
        let basis5 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 2,
        };

        assert!(basis1.is_subset_of(&basis2));
        assert!(!basis2.is_subset_of(&basis1));
        assert!(!basis1.is_subset_of(&basis3));
        assert!(basis1.is_subset_of(&basis4));
        assert!(!basis1.is_subset_of(&basis5));
        assert!(basis4.is_subset_of(&basis4));
    }

    #[test]
    fn test_basis_merge_with() {
        let basis1 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        };
        let basis2 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 2,
            size: 2,
        };
        let merged = basis1.merge_with(&basis2);
        assert_eq!(merged.start_index, 0);
        assert_eq!(merged.size, 4);
    }

    #[test]
    fn test_basis_merge_with_incompatible() {
        let basis1 = Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        };
        let basis2 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: 2,
            size: 2,
        };
        let result = std::panic::catch_unwind(|| {
            basis1.merge_with(&basis2);
        });
        assert!(result.is_err());
    }

    #[test]
    fn test_flat_index() {
        let bases = spin_half_basis(0);
        let indices = [0];
        assert_eq!(flat_index(&bases, &indices), 0);
        let indices = [1];
        assert_eq!(flat_index(&bases, &indices), 1);
    }

    #[test]
    fn test_flat_index_handles_start_index() {
        let mut bases = spin_half_basis(0);
        bases.get_mut(&0).unwrap().start_index = 1;
        let indices = [1];
        assert_eq!(flat_index(&bases, &indices), 0);
        let indices = [2];
        assert_eq!(flat_index(&bases, &indices), 1);
    }

    #[test]
    fn test_flat_index_multiple_bases() {
        let base0 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: 1,
            size: 2,
        };
        let base1 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 3,
        };
        let mut bases = Bases::new();
        // Insert in reverse order just to check things.
        bases.insert(1, base1);
        bases.insert(0, base0);                
        let indices = [1, 0];
        assert_eq!(flat_index(&bases, &indices), 0);
        let indices = [1, 1];
        assert_eq!(flat_index(&bases, &indices), 1);
        let indices = [1, 2];
        assert_eq!(flat_index(&bases, &indices), 2);
        let indices = [2, 0];
        assert_eq!(flat_index(&bases, &indices), 3);
        let indices = [2, 1];
        assert_eq!(flat_index(&bases, &indices), 4);
        let indices = [2, 2];
        assert_eq!(flat_index(&bases, &indices), 5);
    }

    #[test]
    fn test_decompose_flat_index() {
        let bases = spin_half_basis(0);
        let indices = [0];
        assert_eq!(decompose_flat_index(&bases, 0), indices);
        let indices = [1];
        assert_eq!(decompose_flat_index(&bases, 1), indices);
    }

    #[test]
    fn test_decompose_flat_index_handles_start_index() {
        let mut bases = spin_half_basis(0);
        bases.get_mut(&0).unwrap().start_index = 1;
        let indices = [1];
        assert_eq!(decompose_flat_index(&bases, 0), indices);
        let indices = [2];
        assert_eq!(decompose_flat_index(&bases, 1), indices);
    }

    #[test]
    fn test_decompose_flat_index_multiple_bases() {
        let base0 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: 1,
            size: 2,
        };
        let base1 = Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 3,
        };
        let mut bases = Bases::new();
        // Insert in reverse order just to check things.
        bases.insert(1, base1);
        bases.insert(0, base0);
        assert_eq!(decompose_flat_index(&bases, 0), [1, 0]);
        assert_eq!(decompose_flat_index(&bases, 1), [1, 1]);
        assert_eq!(decompose_flat_index(&bases, 2), [1, 2]);
        assert_eq!(decompose_flat_index(&bases, 3), [2, 0]);
        assert_eq!(decompose_flat_index(&bases, 4), [2, 1]);
        assert_eq!(decompose_flat_index(&bases, 5), [2, 2]);

        // test that decompose_flat_index is consistent with flat_index
        for i in 0..6 {
            let indices = decompose_flat_index(&bases, i);
            assert_eq!(flat_index(&bases, &indices), i);
        }
    }

    #[test]
    fn test_flat_index_panics() {
        let bases = spin_half_basis(0);
        let indices = [0, 0];
        let result = std::panic::catch_unwind(|| {
            flat_index(&bases, &indices);
        });
        assert!(result.is_err());

        let indices = [2];
        let result = std::panic::catch_unwind(|| {
            flat_index(&bases, &indices);
        });
        assert!(result.is_err());
    }

    #[test]
    fn test_common_degrees_of_freedom() {
        let mut bases_a = Bases::new();
        bases_a.insert(0, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 2,
        });
        bases_a.insert(1, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 3,
        });

        let mut bases_b = Bases::new();
        bases_b.insert(1, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 3,
        });
        bases_b.insert(2, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 4,
        });

        let common = common_degrees_of_freedom(&bases_a, &bases_b);
        assert_eq!(common, vec![1]);
    }

    #[test]
    fn test_unique_degrees_of_freedom() {
        let mut bases_a = Bases::new();
        bases_a.insert(0, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 2,
        });
        bases_a.insert(1, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 3,
        });

        let mut bases_b = Bases::new();
        bases_b.insert(1, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 3,
        });
        bases_b.insert(2, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 4,
        });

        let (unique_a, unique_b) = unique_degrees_of_freedom(&bases_a, &bases_b);
        assert_eq!(unique_a, vec![0]);
        assert_eq!(unique_b, vec![2]);
    }

    #[test]
    fn test_common_base() {
        let mut bases_a = Bases::new();
        bases_a.insert(0, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        });
        let mut bases_b = Bases::new();
        bases_b.insert(0, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 2,
            size: 2,
        });
        let joined = common_base(&bases_a, &bases_b);
        assert_eq!(joined.get(&0).unwrap().start_index, 0);
        assert_eq!(joined.get(&0).unwrap().size, 4);
    }

    #[test]
    fn test_common_base_multiple_dofs() {
        let mut bases_a = Bases::new();
        bases_a.insert(0, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        });
        bases_a.insert(1, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 2,
            size: 2,
        });
        bases_a.insert(3, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 5,
            size: 8,
        });

        let mut bases_b = Bases::new();
        bases_b.insert(0, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 4,
            size: 2,
        });
        bases_b.insert(1, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 6,
            size: 2,
        });
        bases_b.insert(2, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 10,
        });

        let joined = common_base(&bases_a, &bases_b);
        assert_eq!(joined.len(), 4);
        assert_eq!(joined.get(&0).unwrap().start_index, 0);
        assert_eq!(joined.get(&0).unwrap().size, 6);
        assert_eq!(joined.get(&0).unwrap().basis_type, BasisType::SpinHalfZ);
        assert_eq!(joined.get(&1).unwrap().start_index, 2);
        assert_eq!(joined.get(&1).unwrap().size, 6);
        assert_eq!(joined.get(&1).unwrap().basis_type, BasisType::SpinHalfZ);
        assert_eq!(joined.get(&2).unwrap().start_index, 0);
        assert_eq!(joined.get(&2).unwrap().size, 10);
        assert_eq!(joined.get(&2).unwrap().basis_type, BasisType::Hermitian);
        assert_eq!(joined.get(&3).unwrap().start_index, 5);
        assert_eq!(joined.get(&3).unwrap().size, 8);
        assert_eq!(joined.get(&3).unwrap().basis_type, BasisType::Hermitian);
    }

    #[test]
    fn test_common_base_multiple_dofs_incompatible() {
        let mut bases_a = Bases::new();
        bases_a.insert(0, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        });
        bases_a.insert(1, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 2,
            size: 2,
        });
        bases_a.insert(3, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 5,
            size: 8,
        });

        let mut bases_b = Bases::new();
        bases_b.insert(0, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 4,
            size: 2,
        });
        bases_b.insert(1, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 6,
            size: 2,
        });
        bases_b.insert(2, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 10,
        });

        let result = std::panic::catch_unwind(|| {
            common_base(&bases_a, &bases_b);
        });
        assert!(result.is_err());
    }

    #[test]
    fn test_bases_overlap() {
        let mut bases_a = Bases::new();
        bases_a.insert(0, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 0,
            size: 2,
        });
        bases_a.insert(1, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 2,
            size: 2,
        });

        let mut bases_b = Bases::new();
        bases_b.insert(0, Basis {
            basis_type: BasisType::SpinHalfZ,
            start_index: 4,
            size: 2,
        });
        bases_b.insert(2, Basis {
            basis_type: BasisType::Hermitian,
            start_index: 0,
            size: 10,
        });

        assert!(bases_overlap(&bases_a, &bases_a));
        assert!(bases_overlap(&bases_a, &bases_b));
        bases_b.remove(&0);
        assert!(!bases_overlap(&bases_a, &bases_b));
    }
}
