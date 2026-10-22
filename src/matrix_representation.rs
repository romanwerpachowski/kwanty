/// Matrix representation of quantum Hamiltonians and operators.
use ndarray::{Array1, Array2};
use num_complex::Complex;
use std::sync::LazyLock;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Defines the type of basis used for quantum states.
pub enum BasisType {
    /// Spin 1/2 along Z direction
    SpinHalfZ,
    /// Hermitian polynomials
    Hermitian,
}

#[derive(Debug, Copy, Clone)]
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

#[derive(Debug, Clone, Copy)]
/// Defines the symmetry of the operator.
pub enum OperatorSymmetry {
    /// Hermitian operator.
    Hermitian,
    /// Anti-Hermitian operator.
    AntiHermitian,
    /// An operator with no specific symmetry.
    NoSymmetry,
    /// Both Hermitian and Anti-Hermitian (i.e., zero operator).
    Zero,
}

#[derive(Debug, Clone)]
/// Matrix representation of the operator.
/// NB: doesn't do any automatic validation.
pub struct OperatorMatrix {
    /// Bases used for the matrix representation. Each basis corresponds to a different degree of freedom.
    /// Degrees of freedom must be unique across the bases and in increasing order of dof_index.
    bases: BTreeMap<usize, Basis>,
    /// Matrix coefficients in the tensor product of the bases (full matrix, regardless of symmetry).
    matrix: Array2<Complex<f64>>,
    /// Symmetry of the operator. Can be used to optimize computations.
    symmetry: OperatorSymmetry,
}

fn matrix_is_hermitian(matrix: &Array2<Complex<f64>>) -> bool {
    let (rows, cols) = matrix.dim();
    if rows != cols {
        return false;
    }
    for i in 0..rows {
        for j in 0..cols {
            if matrix[(i, j)] != matrix[(j, i)].conj() {
                return false;
            }
        }
    }
    true
}

fn matrix_is_anti_hermitian(matrix: &Array2<Complex<f64>>) -> bool {
    let (rows, cols) = matrix.dim();
    if rows != cols {
        return false;
    }
    for i in 0..rows {
        for j in 0..cols {
            if matrix[(i, j)] != -matrix[(j, i)].conj() {
                return false;
            }
        }
    }
    true
}

impl OperatorMatrix {
    pub fn new(bases: BTreeMap<usize, Basis>, matrix: Array2<Complex<f64>>, symmetry: OperatorSymmetry) -> Self {
        let operator_matrix = OperatorMatrix {
            bases,
            matrix,
            symmetry,
        };
        if !operator_matrix.is_valid() {
            panic!("Invalid OperatorMatrix");
        }
        operator_matrix
    }

    /// Returns the size of the tensor product basis.
    pub fn basis_size(&self) -> usize {
        self.bases.values().map(|b| b.size).product()
    }

    /// Checks if the operator matrix is valid.
    pub fn is_valid(&self) -> bool {
        // Check if the matrix dimensions match the tensor product of the bases
        let basis_size = self.basis_size();
        if self.matrix.shape() != &[basis_size, basis_size] {
            return false;
        }
        // Check if the matrix satisfies the specified symmetry
        match self.symmetry {
            OperatorSymmetry::Hermitian => matrix_is_hermitian(&self.matrix),
            OperatorSymmetry::AntiHermitian => matrix_is_anti_hermitian(&self.matrix),
            OperatorSymmetry::NoSymmetry => true,
            OperatorSymmetry::Zero => self.matrix.iter().all(|&x| x == Complex::new(0.0, 0.0)),
        }
    }

    /// Returns the basis corresponding to a specific degree of freedom, if it exists.
    pub fn basis_for_dof(&self, dof_index: usize) -> Option<&Basis> {
        self.bases.get(&dof_index)
    }

    /// Checks if the operator acts on a specific degree of freedom.
    pub fn acts_on_dof(&self, dof_index: usize) -> bool {
        self.basis_for_dof(dof_index).is_some()
    }

    /// Returns the flat index in the matrix for a given slice of indices corresponding to each basis.
    /// Panics if the number of indices does not match the number of bases or if any index is out of bounds for its corresponding basis.
    /// The flat index is in the [0, basis_size) range.
    /// # Panics
    ///
    /// Panics if the number of indices does not match the number of bases or if any index is out of bounds for its corresponding basis.
    pub fn flat_index(&self, indices: &[usize]) -> usize {
        if indices.len() != self.bases.len() {
            panic!("Number of indices does not match the number of bases");
        }
        let mut flat_index = 0;
        let mut stride = 1;
        for (i, (_key, basis)) in self.bases.iter().rev().enumerate() {
            let idx = indices[self.bases.len() - 1 - i];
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
    pub fn decompose_flat_index_into(&self, flat_index: usize, indices: &mut [usize]) {
        if indices.len() != self.bases.len() {
            panic!("Number of indices does not match the number of bases");
        }
        let mut remainder = flat_index;
        let n = self.bases.len() - 1;
        for (i, (_key, basis)) in self.bases.iter().rev().enumerate() {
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
    pub fn decompose_flat_index(&self, flat_index: usize) -> Vec<usize> {
        let mut indices = vec![0; self.bases.len()];
        self.decompose_flat_index_into(flat_index, &mut indices);
        indices
    }

    /// Expands the basis for a specific degree of freedom, adjusting the matrix accordingly. Pads with zeros.
    ///
    /// # Panics
    ///
    /// Panics if the operator does not act on the specified degree of freedom, if the new start index is greater than the current start index, or if the new size is smaller than the current size.
    pub fn expand_basis(&self, dof_index: usize, new_start_index: usize, new_size: usize) -> OperatorMatrix {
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
        let old_start_index = expanded_basis.start_index;
        let expanded_basis = Basis {
            basis_type: expanded_basis.basis_type,
            start_index: new_start_index,
            size: new_size,
        };
        let mut new_bases = self.bases.clone();
        *new_bases.get_mut(&dof_index).unwrap() = expanded_basis;
        let new_basis_size = new_bases.values().map(|b| b.size).product::<usize>();
        let new_matrix = Array2::zeros((new_basis_size, new_basis_size));
        let dof_offset = old_start_index - new_start_index;
        assert!(dof_offset >= 0);
        let old_operator_basis_size = self.basis_size();
        let mut indices_r = vec![0; self.bases.len()];
        let mut indices_c = vec![0; self.bases.len()];
        let mut new_operator = OperatorMatrix::new(new_bases, new_matrix, self.symmetry);
        for i in 0..old_operator_basis_size {
            self.decompose_flat_index_into(i, &mut indices_r);
            let new_i = new_operator.flat_index(&indices_r);
            for j in 0..old_operator_basis_size {
                self.decompose_flat_index_into(j, &mut indices_c);
                let new_j = new_operator.flat_index(&indices_c);
                new_operator.matrix[[new_i, new_j]] = self.matrix[[i, j]];
            }
        }
        new_operator
    }
}

static SPIN_HALF_Z_BASIS: Basis = Basis {
    basis_type: BasisType::SpinHalfZ,
    start_index: 0,
    size: 2,
};

static PAULI_X: LazyLock<Array2<Complex<f64>>> = LazyLock::new(|| {
    Array2::from_shape_vec(
        (2, 2),
        vec![
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 0.0),
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 0.0),
        ],
    )
    .unwrap()
});

static PAULI_Y: LazyLock<Array2<Complex<f64>>> = LazyLock::new(|| {
    Array2::from_shape_vec(
        (2, 2),
        vec![
            Complex::new(0.0, 0.0),
            Complex::new(0.0, -1.0),
            Complex::new(0.0, 1.0),
            Complex::new(0.0, 0.0),
        ],
    )
    .unwrap()
});

static PAULI_Z: LazyLock<Array2<Complex<f64>>> = LazyLock::new(|| {
    Array2::from_shape_vec(
        (2, 2),
        vec![
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(-1.0, 0.0),
        ],
    )
    .unwrap()
});

fn spin_half_x_operator(dof_index: usize) -> OperatorMatrix {
    OperatorMatrix::new(
        BTreeMap::from([(dof_index, SPIN_HALF_Z_BASIS)]),
        PAULI_X.clone(),
        OperatorSymmetry::Hermitian,
    )
}

fn spin_half_y_operator(dof_index: usize) -> OperatorMatrix {
    OperatorMatrix::new(
        BTreeMap::from([(dof_index, SPIN_HALF_Z_BASIS)]),
        PAULI_Y.clone(),
        OperatorSymmetry::AntiHermitian,
    )
}

fn spin_half_z_operator(dof_index: usize) -> OperatorMatrix {
    OperatorMatrix::new(
        BTreeMap::from([(dof_index, SPIN_HALF_Z_BASIS)]),
        PAULI_Z.clone(),
        OperatorSymmetry::Hermitian,
    )
}

fn identity_operator(basis_type: BasisType, dof_index: usize, start_index: usize, size: usize) -> OperatorMatrix {
    let identity_matrix = Array2::from_diag(&Array1::from_elem((size,), Complex::new(1.0, 0.0)));
    OperatorMatrix::new(
        BTreeMap::from([(dof_index, Basis {
            basis_type,
            start_index,
            size,
        })]),
        identity_matrix,
        OperatorSymmetry::Hermitian,
    )
}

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

    #[test]
    fn test_pauli_matrices() {
        // Test Pauli X matrix
        assert_eq!(PAULI_X[(0, 0)], Complex::new(0.0, 0.0));
        assert_eq!(PAULI_X[(0, 1)], Complex::new(1.0, 0.0));
        assert_eq!(PAULI_X[(1, 0)], Complex::new(1.0, 0.0));
        assert_eq!(PAULI_X[(1, 1)], Complex::new(0.0, 0.0));

        // Test Pauli Y matrix
        assert_eq!(PAULI_Y[(0, 0)], Complex::new(0.0, 0.0));
        assert_eq!(PAULI_Y[(0, 1)], Complex::new(0.0, -1.0));
        assert_eq!(PAULI_Y[(1, 0)], Complex::new(0.0, 1.0));
        assert_eq!(PAULI_Y[(1, 1)], Complex::new(0.0, 0.0));

        // Test Pauli Z matrix
        assert_eq!(PAULI_Z[(0, 0)], Complex::new(1.0, 0.0));
        assert_eq!(PAULI_Z[(0, 1)], Complex::new(0.0, 0.0));
        assert_eq!(PAULI_Z[(1, 0)], Complex::new(0.0, 0.0));
        assert_eq!(PAULI_Z[(1, 1)], Complex::new(-1.0, 0.0));
    }

    #[test]
    fn test_matrix_is_hermitian() {
        let hermitian_matrix = Array2::from_shape_vec(
            (2, 2),
            vec![
                Complex::new(1.0, 0.0),
                Complex::new(2.0, 1.0),
                Complex::new(2.0, -1.0),
                Complex::new(3.0, 0.0),
            ],
        )
        .unwrap();
        assert!(matrix_is_hermitian(&hermitian_matrix));

        let non_hermitian_matrix = Array2::from_shape_vec(
            (2, 2),
            vec![
                Complex::new(1.0, 0.0),
                Complex::new(2.0, 1.0),
                Complex::new(3.0, -1.0),
                Complex::new(4.0, 0.0),
            ],
        )
        .unwrap();
        assert!(!matrix_is_hermitian(&non_hermitian_matrix));
    }

    #[test]
    fn test_matrix_is_anti_hermitian() {
        let anti_hermitian_matrix = Array2::from_shape_vec(
            (2, 2),
            vec![
                Complex::new(0.0, 0.0),
                Complex::new(0.0, 1.0),
                Complex::new(0.0, 1.0),
                Complex::new(0.0, 0.0),
            ],
        )
        .unwrap();
        assert!(matrix_is_anti_hermitian(&anti_hermitian_matrix));
        let non_anti_hermitian_matrix = Array2::from_shape_vec(
            (2, 2),
            vec![
                Complex::new(0.0, 0.0),
                Complex::new(1.0, 1.0),
                Complex::new(1.0, -1.0),
                Complex::new(0.0, 0.0),
            ],
        )
        .unwrap();
        assert!(!matrix_is_anti_hermitian(&non_anti_hermitian_matrix));
    }

    #[test]
    fn test_operator_matrix_basis_size() {
        let mut operator_matrix = spin_half_x_operator(0);
        operator_matrix.bases.insert(1, SPIN_HALF_Z_BASIS);
        assert_eq!(operator_matrix.basis_size(), 4);
    }

    #[test]
    fn test_operator_matrix_is_valid() {
        let operator_matrix = spin_half_x_operator(0);
        assert!(operator_matrix.is_valid());

        let mut invalid_operator_matrix = operator_matrix.clone();
        invalid_operator_matrix.matrix = Array2::zeros((3, 3));
        assert!(!invalid_operator_matrix.is_valid());

        let mut invalid_operator_matrix = operator_matrix.clone();
        invalid_operator_matrix.symmetry = OperatorSymmetry::AntiHermitian;
        assert!(!invalid_operator_matrix.is_valid());
    }

    #[test]
    fn test_operator_matrix_acts_on_dof() {
        let operator_matrix = spin_half_x_operator(0);
        assert!(operator_matrix.acts_on_dof(0));
        assert!(!operator_matrix.acts_on_dof(1));
    }

    #[test]
    fn test_operator_matrix_flat_index() {
        let operator_matrix = spin_half_x_operator(0);
        let indices = [0];
        assert_eq!(operator_matrix.flat_index(&indices), 0);
        let indices = [1];
        assert_eq!(operator_matrix.flat_index(&indices), 1);
    }

    #[test]
    fn test_operator_matrix_flat_index_handles_start_index() {
        let mut operator_matrix = spin_half_x_operator(0);
        operator_matrix.bases.get_mut(&0).unwrap().start_index = 1;
        let indices = [1];
        assert_eq!(operator_matrix.flat_index(&indices), 0);
        let indices = [2];
        assert_eq!(operator_matrix.flat_index(&indices), 1);
    }

    #[test]
    fn test_operator_matrix_flat_index_multiple_bases() {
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
        let mut bases = BTreeMap::new();
        // Insert in reverse order just to check things.
        bases.insert(1, base1);
        bases.insert(0, base0);                
        let operator_matrix = OperatorMatrix {
            matrix: Array2::zeros((6, 6)),
            bases,
            symmetry: OperatorSymmetry::Hermitian,
        };
        let indices = [1, 0];
        assert_eq!(operator_matrix.flat_index(&indices), 0);
        let indices = [1, 1];
        assert_eq!(operator_matrix.flat_index(&indices), 1);
        let indices = [1, 2];
        assert_eq!(operator_matrix.flat_index(&indices), 2);
        let indices = [2, 0];
        assert_eq!(operator_matrix.flat_index(&indices), 3);
        let indices = [2, 1];
        assert_eq!(operator_matrix.flat_index(&indices), 4);
        let indices = [2, 2];
        assert_eq!(operator_matrix.flat_index(&indices), 5);
    }

    #[test]
    fn test_operator_matrix_decompose_flat_index() {
        let operator_matrix = spin_half_x_operator(0);
        let indices = [0];
        assert_eq!(operator_matrix.decompose_flat_index(0), indices);
        let indices = [1];
        assert_eq!(operator_matrix.decompose_flat_index(1), indices);
    }

    #[test]
    fn test_operator_matrix_decompose_flat_index_handles_start_index() {
        let mut operator_matrix = spin_half_x_operator(0);
        operator_matrix.bases.get_mut(&0).unwrap().start_index = 1;
        let indices = [1];
        assert_eq!(operator_matrix.decompose_flat_index(0), indices);
        let indices = [2];
        assert_eq!(operator_matrix.decompose_flat_index(1), indices);
    }

    #[test]
    fn test_operator_matrix_decompose_flat_index_multiple_bases() {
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
        let mut bases = BTreeMap::new();
        // Insert in reverse order just to check things.
        bases.insert(1, base1);
        bases.insert(0, base0);
        let operator_matrix = OperatorMatrix {
            matrix: Array2::zeros((6, 6)),
            bases,
            symmetry: OperatorSymmetry::Hermitian,
        };
        assert_eq!(operator_matrix.decompose_flat_index(0), vec![1, 0]);
        assert_eq!(operator_matrix.decompose_flat_index(1), vec![1, 1]);
        assert_eq!(operator_matrix.decompose_flat_index(2), vec![1, 2]);
        assert_eq!(operator_matrix.decompose_flat_index(3), vec![2, 0]);
        assert_eq!(operator_matrix.decompose_flat_index(4), vec![2, 1]);
        assert_eq!(operator_matrix.decompose_flat_index(5), vec![2, 2]);

        // test that decompose_flat_index is consistent with flat_index
        for i in 0..6 {
            let indices = operator_matrix.decompose_flat_index(i);
            assert_eq!(operator_matrix.flat_index(&indices), i);
        }
    }

    #[test]
    fn test_operator_matrix_flat_index_panics() {
        let operator_matrix = spin_half_x_operator(0);
        let indices = [0, 0];
        let result = std::panic::catch_unwind(|| {
            operator_matrix.flat_index(&indices);
        });
        assert!(result.is_err());

        let indices = [2];
        let result = std::panic::catch_unwind(|| {
            operator_matrix.flat_index(&indices);
        });
        assert!(result.is_err());
    }

    #[test]
    fn test_operator_matrix_expand_basis() {
        let mut operator_matrix = spin_half_x_operator(0);
        operator_matrix.matrix[[0, 0]] = 1.0.into();
        operator_matrix.matrix[[0, 1]] = 2.0.into();
        operator_matrix.matrix[[1, 0]] = 3.0.into();
        operator_matrix.matrix[[1, 1]] = 4.0.into();
        let old_start_index = 1;
        operator_matrix.bases.get_mut(&0).unwrap().start_index = old_start_index;
        let new_start_index = 0;
        let new_size = 4;
        let expanded_operator_matrix = operator_matrix.expand_basis(0, new_start_index, new_size);
        assert_eq!(expanded_operator_matrix.matrix.nrows(), new_size);
        assert_eq!(expanded_operator_matrix.matrix.ncols(), new_size);
        assert_eq!(expanded_operator_matrix.bases.get(&0).unwrap().start_index, new_start_index);
        assert_eq!(expanded_operator_matrix.bases.get(&0).unwrap().size, new_size);
        println!("Expanded operator matrix:\n{:?}", expanded_operator_matrix.matrix);
        for i in 0..new_size {
            for j in 0..new_size {
                if i >= old_start_index && i < old_start_index + 2 && j >= old_start_index && j < old_start_index + 2 {
                    assert_eq!(expanded_operator_matrix.matrix[[i, j]], operator_matrix.matrix[[i - old_start_index, j - old_start_index]]);
                } else {
                    assert_eq!(expanded_operator_matrix.matrix[[i, j]], 0.0.into());
                }
            }
        }
    }

    #[test]
    fn test_operator_matrix_expand_basis_multiple_bases() {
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
        let mut bases = BTreeMap::new();
        bases.insert(0, base0);
        bases.insert(1, base1);        
        let operator_matrix = OperatorMatrix {
            matrix: Array2::ones((old_size * old_size, old_size * old_size)),
            bases,
            symmetry: OperatorSymmetry::Hermitian,
        };
        let new_start_index0 = 0;
        let new_size0 = 4;
        let new_start_index1 = 1;
        let new_size1 = 3;
        let operator_matrix = operator_matrix.expand_basis(0, new_start_index0, new_size0);
        let operator_matrix = operator_matrix.expand_basis(1, new_start_index1, new_size1);
        assert_eq!(operator_matrix.matrix.nrows(), new_size0 * new_size1);
        assert_eq!(operator_matrix.matrix.ncols(), new_size0 * new_size1);
        assert_eq!(operator_matrix.bases.get(&0).unwrap().start_index, new_start_index0);
        assert_eq!(operator_matrix.bases.get(&1).unwrap().start_index, new_start_index1);
        assert_eq!(operator_matrix.bases.get(&0).unwrap().size, new_size0);
        assert_eq!(operator_matrix.bases.get(&1).unwrap().size, new_size1);
        for i0 in new_start_index0..new_start_index0 + new_size0 {
            for i1 in new_start_index1..new_start_index1 + new_size1 {
                let k = operator_matrix.flat_index(&[i0, i1]);
                for j0 in new_start_index0..new_start_index0 + new_size0 {
                    for j1 in new_start_index1..new_start_index1 + new_size1 {
                        let l = operator_matrix.flat_index(&[j0, j1]);
                        if i0 >= old_start_index0 && i0 < old_start_index0 + old_size && i1 >= old_start_index1 && i1 < old_start_index1 + old_size && j0 >= old_start_index0 && j0 < old_start_index0 + old_size && j1 >= old_start_index1 && j1 < old_start_index1 + old_size {
                            assert_eq!(operator_matrix.matrix[[k, l]], 1.0.into());
                        } else {
                            assert_eq!(operator_matrix.matrix[[k, l]], 0.0.into());
                        }
                    }
                }
            }
        }
    }
}
