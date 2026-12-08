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
}

pub type Bases = BTreeMap<usize, Basis>;


#[cfg(test)]
mod tests {
    use super::*;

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
}