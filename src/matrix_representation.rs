/// Matrix representation of quantum Hamiltonians and operators.
use ndarray::{s, Array1, Array2};
use num_complex::Complex;
use std::sync::LazyLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Defines the type of basis used for quantum states.
pub enum BasisType {
    /// Spin 1/2 along Z direction
    SpinHalfZ,
    /// Hermitian polynomials
    Hermitian,
}

#[derive(Debug, Clone)]
/// Represents a basis for quantum states.
pub struct Basis {
    /// Type of basis.
    pub basis_type: BasisType,
    /// Index of the degree of freedom (dof) this basis corresponds to.
    pub dof_index: usize,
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

    /// Checks if two bases are compatible (i.e., they correspond to the same degree of freedom and basis type).
    pub fn compatible_with(&self, other: &Basis) -> bool {
        self.dof_index == other.dof_index && self.basis_type == other.basis_type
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
    bases: Vec<Basis>,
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
    pub fn new(bases: Vec<Basis>, matrix: Array2<Complex<f64>>, symmetry: OperatorSymmetry) -> Self {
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
        self.bases.iter().map(|b| b.size).product()
    }

    /// Checks if the operator matrix is valid.
    pub fn is_valid(&self) -> bool {
        // Check if the matrix dimensions match the tensor product of the bases
        let basis_size = self.basis_size();
        if self.matrix.shape() != &[basis_size, basis_size] {
            return false;
        }
        // Check if each degree of freedom is unique in the bases and in increasing order of dof_index
        for i in 1..self.bases.len() {
            if self.bases[i].dof_index <= self.bases[i - 1].dof_index {
                return false;
            }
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
        self.bases.iter().find(|b| b.dof_index == dof_index)
    }

    /// Checks if the operator acts on a specific degree of freedom.
    pub fn acts_on_dof(&self, dof_index: usize) -> bool {
        self.basis_for_dof(dof_index).is_some()
    }

    /// Returns the flat index in the matrix for a given slice of indices corresponding to each basis.
    /// Panics if the number of indices does not match the number of bases or if any index is out of bounds for its corresponding basis.
    pub fn flat_index(&self, indices: &[usize]) -> usize {
        if indices.len() != self.bases.len() {
            panic!("Number of indices does not match the number of bases");
        }
        let mut flat_index = 0;
        let mut stride = 1;
        for (i, basis) in self.bases.iter().rev().enumerate() {
            let idx = indices[self.bases.len() - 1 - i];
            if idx < basis.start_index || idx >= basis.end_index() {
                panic!("Index out of bounds for basis");
            }
            flat_index += (idx - basis.start_index) * stride;
            stride *= basis.size;
        }
        flat_index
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
        let old_size = expanded_basis.size;
        let expanded_basis = Basis {
            basis_type: expanded_basis.basis_type,
            dof_index: expanded_basis.dof_index,
            start_index: new_start_index,
            size: new_size,
        };
        let mut new_bases = self.bases.clone();
        for basis in &mut new_bases {
            if basis.dof_index == dof_index {
                basis.start_index = new_start_index;
                basis.size = new_size;
                break;
            }
        }
        let mut new_matrix = Array2::zeros((new_bases.iter().map(|b| b.size).product::<usize>(), new_bases.iter().map(|b| b.size).product::<usize>()));
        // Copy the existing matrix elements into the appropriate positions in the new matrix.
        let offset = old_start_index - new_start_index;
        new_matrix
            .slice_mut(s![offset..offset + old_size, offset..offset + old_size])
            .assign(&self.matrix);
        OperatorMatrix::new(new_bases, new_matrix, self.symmetry)
    }
}

fn spin_half_z_basis(dof_index: usize) -> Basis {
    Basis {
        basis_type: BasisType::SpinHalfZ,
        dof_index,
        start_index: 0,
        size: 2,
    }
}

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
        vec![spin_half_z_basis(dof_index)],
        PAULI_X.clone(),
        OperatorSymmetry::Hermitian,
    )
}

fn spin_half_y_operator(dof_index: usize) -> OperatorMatrix {
    OperatorMatrix::new(
        vec![spin_half_z_basis(dof_index)],
        PAULI_Y.clone(),
        OperatorSymmetry::AntiHermitian,
    )
}

fn spin_half_z_operator(dof_index: usize) -> OperatorMatrix {
    OperatorMatrix::new(
        vec![spin_half_z_basis(dof_index)],
        PAULI_Z.clone(),
        OperatorSymmetry::Hermitian,
    )
}

fn identity_operator(basis_type: BasisType, dof_index: usize, start_index: usize, size: usize) -> OperatorMatrix {
    let identity_matrix = Array2::from_diag(&Array1::from_elem((size,), Complex::new(1.0, 0.0)));
    OperatorMatrix::new(
        vec![Basis {
            basis_type,
            dof_index,
            start_index,
            size,
        }],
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
            dof_index: 0,
            start_index: 0,
            size: 2,
        };
        assert_eq!(basis.end_index(), 2);
    }

    #[test]
    fn test_basis_is_compatible_with() {
        let basis1 = Basis {
            basis_type: BasisType::SpinHalfZ,
            dof_index: 0,
            start_index: 0,
            size: 2,
        };
        let basis2 = Basis {
            basis_type: BasisType::SpinHalfZ,
            dof_index: 0,
            start_index: 2,
            size: 2,
        };
        let basis3 = Basis {
            basis_type: BasisType::Hermitian,
            dof_index: 0,
            start_index: 4,
            size: 2,
        };
        let basis4 = Basis {
            basis_type: BasisType::SpinHalfZ,
            dof_index: 1,
            start_index: 6,
            size: 2,
        };

        assert!(basis1.compatible_with(&basis2));
        assert!(!basis1.compatible_with(&basis3));
        assert!(!basis1.compatible_with(&basis4));
    }

    #[test]
    fn test_basis_is_subset_of() {
        let basis1 = Basis {
            basis_type: BasisType::SpinHalfZ,
            dof_index: 0,
            start_index: 0,
            size: 2,
        };
        let basis2 = Basis {
            basis_type: BasisType::SpinHalfZ,
            dof_index: 0,
            start_index: 0,
            size: 4,
        };
        let basis3 = Basis {
            basis_type: BasisType::SpinHalfZ,
            dof_index: 0,
            start_index: 2,
            size: 2,
        };
        let basis4 = Basis {
            basis_type: BasisType::SpinHalfZ,
            dof_index: 1,
            start_index: 0,
            size: 2,
        };
        let basis5 = Basis {
            basis_type: BasisType::Hermitian,
            dof_index: 0,
            start_index: 0,
            size: 2,
        };

        assert!(basis1.is_subset_of(&basis2));
        assert!(!basis2.is_subset_of(&basis1));
        assert!(!basis1.is_subset_of(&basis3));
        assert!(!basis1.is_subset_of(&basis4));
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
        operator_matrix.bases.push(spin_half_z_basis(1));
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

        let indices = [0, 0];
        let mut operator_matrix = spin_half_x_operator(0);
        operator_matrix.bases.push(spin_half_z_basis(1));
        assert_eq!(operator_matrix.flat_index(&indices), 0);
        let indices = [0, 1];
        assert_eq!(operator_matrix.flat_index(&indices), 1);
        let indices = [1, 0];
        assert_eq!(operator_matrix.flat_index(&indices), 2);
        let indices = [1, 1];
        assert_eq!(operator_matrix.flat_index(&indices), 3);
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
        let operator_matrix = spin_half_x_operator(0);
        let expanded_operator_matrix = operator_matrix.expand_basis(0, 0, 4);
        assert_eq!(expanded_operator_matrix.matrix.nrows(), 4);
        assert_eq!(expanded_operator_matrix.matrix.ncols(), 4);
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(expanded_operator_matrix.matrix[[i, j]], operator_matrix.matrix[[i, j]]);
            }
        }
        // Check that the new elements are zero
        for i in 2..4 {
            for j in 0..4 {
                assert_eq!(expanded_operator_matrix.matrix[[i, j]], Complex::<f64>::new(0.0, 0.0));
            }
        }
        for i in 0..4 {
            for j in 2..4 {
                assert_eq!(expanded_operator_matrix.matrix[[i, j]], Complex::<f64>::new(0.0, 0.0));
            }
        }
    }
}
