/// Matrix representation of quantum operators.
use ndarray::{Array1, Array2};
use num_complex::Complex;
use std::collections::BTreeMap;
use std::ops;
use std::sync::LazyLock;

use crate::bases::{Bases, Basis, BasisType, SPIN_HALF_Z_BASIS, are_subset_of, bases_overlap, common_degrees_of_freedom, decompose_flat_index_into, unique_degrees_of_freedom};
use crate::basis_representation::BasisRepresentation;
use crate::vector_representation::StateVector;


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

#[derive(Debug, Clone, PartialEq)]
/// Matrix representation of a quantum operator.
/// NB: doesn't do any automatic validation.
pub struct OperatorMatrix {
    /// Bases used for the matrix representation. Each basis corresponds to a different degree of freedom.
    /// Degrees of freedom must be unique across the bases and in increasing order of dof_index.
    bases: Bases,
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

impl BasisRepresentation for OperatorMatrix {
    fn get_bases(&self) -> &Bases {
        &self.bases
    }

    fn is_valid(&self) -> bool {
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

    fn expand_basis_in_place(&mut self, dof_index: usize, new_start_index: usize, new_size: usize) {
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

        let old_operator_basis_size = self.basis_size();
        let old_bases = self.bases.clone();
        let old_bases_len = old_bases.len();
        let old_matrix = self.matrix.clone();

        *self.bases.get_mut(&dof_index).unwrap() = expanded_basis;
        let new_basis_size = self.basis_size();        
        
        let mut indices_r = vec![0; old_bases_len];
        let mut indices_c = vec![0; old_bases_len];

        self.matrix = Array2::zeros((new_basis_size, new_basis_size));
        
        for old_i in 0..old_operator_basis_size {
            decompose_flat_index_into(&old_bases, old_i, &mut indices_r);            
            let new_i = self.flat_index(&indices_r);
            for old_j in 0..old_operator_basis_size {
                decompose_flat_index_into(&old_bases, old_j, &mut indices_c);
                let new_j = self.flat_index(&indices_c);
                self.matrix[[new_i, new_j]] = old_matrix[[old_i, old_j]];
            }
        }
        assert!(self.is_valid(), "Invalid OperatorMatrix after expanding basis");
    }
}

impl OperatorMatrix {
    /// Creates a new operator matrix with the specified bases, matrix, and symmetry.
    /// Panics if the resulting operator matrix is not valid.
    pub fn new(bases: Bases, matrix: Array2<Complex<f64>>, symmetry: OperatorSymmetry) -> Self {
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

    /// Creates a zero operator matrix with the specified bases.
    /// The resulting matrix will have all elements set to zero and symmetry set to `Zero`.
    /// Panics if the bases are empty.
    pub fn zero(bases: Bases) -> Self {
        if bases.is_empty() {
            panic!("Bases cannot be empty");
        }
        let basis_size = bases.values().map(|b| b.size).product();
        let matrix = Array2::from_elem((basis_size, basis_size), Complex::new(0.0, 0.0));
        OperatorMatrix::new(bases, matrix, OperatorSymmetry::Zero)
    }

    /// Creates a new operator matrix with all diagonal elements set to one, others to zero, and Hermitian symmetry.
    /// Panics if the bases are empty.
    pub fn identity(bases: &Bases) -> Self {
        if bases.is_empty() {
            panic!("Bases cannot be empty");
        }
        let basis_size = bases.values().map(|b| b.size).product();
        let matrix = Array2::eye(basis_size);
        OperatorMatrix::new(bases.clone(), matrix, OperatorSymmetry::Hermitian)
    }

    pub fn spin_half_x_operator(dof_index: usize) -> Self {
        OperatorMatrix::new(
            Bases::from([(dof_index, SPIN_HALF_Z_BASIS)]),
            PAULI_X.clone(),
            OperatorSymmetry::Hermitian,
        )
    }

    pub fn spin_half_y_operator(dof_index: usize) -> Self {
        OperatorMatrix::new(
            Bases::from([(dof_index, SPIN_HALF_Z_BASIS)]),
            PAULI_Y.clone(),
            OperatorSymmetry::Hermitian,
        )
    }

    pub fn spin_half_z_operator(dof_index: usize) -> Self {
        OperatorMatrix::new(
            Bases::from([(dof_index, SPIN_HALF_Z_BASIS)]),
            PAULI_Z.clone(),
            OperatorSymmetry::Hermitian,
        )
    }

    /// Computes the tensor product of this operator matrix with another operator matrix.
    /// The resulting operator acts on the combined Hilbert space of both operators (a tensor product of the individual Hilbert spaces).
    /// The resulting operator has a basis that is the union of the bases of both operators.
    /// Panics if the bases of the two operators have overlapping degrees of freedom.
    pub fn tensor_product(&self, other: &OperatorMatrix) -> OperatorMatrix {
        if bases_overlap(&self.bases, &other.bases) {
            panic!("Bases of the two operators have overlapping degrees of freedom");
        }
        let mut new_bases = self.bases.clone();
        new_bases.extend(other.bases.clone());
        let mut new_operator = OperatorMatrix::zero(new_bases);

        // Tensor product of operators A and B has matrix elements given by the Kronecker product of their matrices.
        // (A ⊗ B)_{(i,k),(j,l)} = A_{i,j} * B_{k,l}.
        // Here it's more complicated because the bases of the two operators may not be contiguous in the new operator's basis.
        // We need to map the indices of the new operator's basis to the corresponding indices of the original operators' bases.

        let self_num_dofs = self.bases.len();
        let other_num_dofs = other.bases.len();
        let total_num_dofs = self_num_dofs + other_num_dofs;
        let mut indices_r = vec![0; total_num_dofs];
        let mut indices_c = vec![0; total_num_dofs];
        let mut self_indices_r = vec![0; self_num_dofs];
        let mut self_indices_c = vec![0; self_num_dofs];
        let mut other_indices_r = vec![0; other_num_dofs];
        let mut other_indices_c = vec![0; other_num_dofs];

        // Maps new operator's DOF indices to their positions in the flattened index arrays.
        let mut new_operator_dof_to_pos = BTreeMap::new();
        for (pos, &dof_idx) in new_operator.bases.keys().enumerate() {
            new_operator_dof_to_pos.insert(dof_idx, pos);
        }

        // Determine the positions of the original operators' DOFs in the new operator's flattened index arrays.
        let mut self_pos_in_new_operator = vec![0; self_num_dofs];
        let mut other_pos_in_new_operator = vec![0; other_num_dofs];
        for (idx, &dof_idx) in self.bases.keys().enumerate() {
            self_pos_in_new_operator[idx] = *new_operator_dof_to_pos.get(&dof_idx).unwrap();
        }
        for (idx, &dof_idx) in other.bases.keys().enumerate() {
            other_pos_in_new_operator[idx] = *new_operator_dof_to_pos.get(&dof_idx).unwrap();
        }

        for self_flat_index_r in 0..self.matrix.nrows() {
            self.decompose_flat_index_into(self_flat_index_r, &mut self_indices_r[..self_num_dofs]);
            for (idx, &pos) in self_pos_in_new_operator.iter().enumerate() {
                indices_r[pos] = self_indices_r[idx];
            }
            for other_flat_index_r in 0..other.matrix.nrows() {
                other.decompose_flat_index_into(other_flat_index_r, &mut other_indices_r[..other_num_dofs]);
                for (idx, &pos) in other_pos_in_new_operator.iter().enumerate() {
                    indices_r[pos] = other_indices_r[idx];
                }
                let new_i = new_operator.flat_index(&indices_r);
                for self_flat_index_c in 0..self.matrix.ncols() {
                    self.decompose_flat_index_into(self_flat_index_c, &mut self_indices_c[..self_num_dofs]);
                    for (idx, &pos) in self_pos_in_new_operator.iter().enumerate() {
                        indices_c[pos] = self_indices_c[idx];
                    }
                    for other_flat_index_c in 0..other.matrix.ncols() {
                        other.decompose_flat_index_into(other_flat_index_c, &mut other_indices_c[..other_num_dofs]);
                        for (idx, &pos) in other_pos_in_new_operator.iter().enumerate() {
                            indices_c[pos] = other_indices_c[idx];
                        }
                        let new_j = new_operator.flat_index(&indices_c);
                        new_operator.matrix[[new_i, new_j]] = self.matrix[[self_flat_index_r, self_flat_index_c]] * other.matrix[[other_flat_index_r, other_flat_index_c]];
                    }
                }
            }
        }
        new_operator.symmetry = tensor_product_symmetry(self.symmetry, other.symmetry);
        assert!(new_operator.is_valid());
        new_operator
    }

    /// Converts two representation objects to a common set of bases.
    /// Returns a tuple containing the two representations in the common bases.
    /// Objects are always cloned, even if they already share the same bases.
    /// It is assumed that each operator acts as an identity on the unique degrees of freedom of the other operator.
    /// Panics if the bases corresponding to common degrees of freedom are incompatible.    
    fn to_common_bases(op_a: &OperatorMatrix, op_b: &OperatorMatrix) -> (OperatorMatrix, OperatorMatrix) {
        let mut op_a = op_a.clone();
        let mut op_b = op_b.clone();
        if op_a.bases == op_b.bases {
            return (op_a, op_b);
        }

        // Find common degrees of freedom and expand their bases to minimum common range.
        let common_dofs = common_degrees_of_freedom(&op_a.bases, &op_b.bases);
        for &dof in &common_dofs {
            let base_a = &op_a.bases[&dof];
            let base_b = &op_b.bases[&dof];
            if !base_a.compatible_with(base_b) {
                panic!("Incompatible bases for common degree of freedom: {}", dof);
            }
            let min_start_index = base_a.start_index.min(base_b.start_index);
            let max_end_index = (base_a.start_index + base_a.size).max(base_b.start_index + base_b.size);
            let new_size = max_end_index - min_start_index;
            op_a = op_a.expand_basis(dof, min_start_index, new_size);
            op_b = op_b.expand_basis(dof, min_start_index, new_size);
        }

        // Find degrees of freedom that are unique to each operator and expand their bases accordingly.
        // It is assumed that each operator acts as an identity on the unique degrees of freedom of the other operator.
        let (unique_dofs_a, unique_dofs_b) = unique_degrees_of_freedom(&op_a.bases, &op_b.bases);
        for &dof in &unique_dofs_a {
            let base_a = &op_a.bases[&dof];
            op_b = op_b.tensor_product(&Self::identity(&Bases::from([(dof, base_a.clone())])));
        }
        for &dof in &unique_dofs_b {
            let base_b = &op_b.bases[&dof];
            op_a = op_a.tensor_product(&Self::identity(&Bases::from([(dof, base_b.clone())])));
        }

        return (op_a, op_b);
    }

    /// Calculates <x|O|y> for the given state vectors |x> and |y>.
    ///
    /// # Arguments
    ///
    /// * `x` - The bra state vector.
    /// * `y` - The ket state vector.
    ///
    /// # Returns
    ///
    /// The matrix element <x|O|y> as a complex number.
    /// # Panics
    ///
    /// Panics if the state vectors are not compatible with the operator's bases.
    pub fn matrix_element(&self, x: &StateVector, y: &StateVector) -> Complex<f64> {
        if self.bases == *x.get_bases() && self.bases == *y.get_bases() {
            // Fast calculation for the case when the bases of the operator and the state vectors match exactly.
            let mut result = Complex::new(0.0, 0.0);
            for i in 0..x.basis_size() {
                result += x.get_at_flat_index(i).conj() * self.matrix[(i, i)] * y.get_at_flat_index(i);
            }
            return result;
        }
        if !are_subset_of(&x.get_bases(), &self.bases) || !are_subset_of(&y.get_bases(), &self.bases) {
            panic!("State vectors are not compatible with the operator's bases");
        }
        let basis_size_x = x.basis_size();
        let basis_size_y = y.basis_size();
        let mut result = Complex::new(0.0, 0.0);
        let mut indices_x = vec![0; x.get_bases().len()];
        let mut indices_y = vec![0; y.get_bases().len()];
        for i_x in 0..basis_size_x {
            x.decompose_flat_index_into(i_x, &mut indices_x);
            let flat_index_op_x = self.flat_index(&indices_x);
            for i_y in 0..basis_size_y {
                y.decompose_flat_index_into(i_y, &mut indices_y);
                let flat_index_op_y = self.flat_index(&indices_y);
                result += x.get_at_flat_index(i_x).conj() * self.matrix[(flat_index_op_x, flat_index_op_y)] * y.get_at_flat_index(i_y);
            }
        }
        result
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

fn harmonic_oscillator_hamiltonian(dof_index: usize, frequency: f64, num_levels: usize) -> OperatorMatrix {
    let basis = Basis {
        basis_type: BasisType::Hermitian,
        start_index: 0,
        size: num_levels,
    };
    let mut matrix = Array2::zeros((num_levels, num_levels));
    for n in 0..num_levels {
        let energy = frequency * (n as f64 + 0.5);
        matrix[(n, n)] = Complex::new(energy, 0.0);
    }
    OperatorMatrix::new(
        Bases::from([(dof_index, basis)]),
        matrix,
        OperatorSymmetry::Hermitian,
    )
}

fn identity_operator(basis_type: BasisType, dof_index: usize, start_index: usize, size: usize) -> OperatorMatrix {
    let identity_matrix = Array2::from_diag(&Array1::from_elem((size,), Complex::new(1.0, 0.0)));
    OperatorMatrix::new(
        Bases::from([(dof_index, Basis {
            basis_type,
            start_index,
            size,
        })]),
        identity_matrix,
        OperatorSymmetry::Hermitian,
    )
}

fn tensor_product_symmetry(symmetry1: OperatorSymmetry, symmetry2: OperatorSymmetry) -> OperatorSymmetry {
    if symmetry1 == symmetry2 {
        symmetry1
    } else if symmetry1 == OperatorSymmetry::Zero {
        OperatorSymmetry::Zero
    } else if symmetry2 == OperatorSymmetry::Zero {
        OperatorSymmetry::Zero
    } else {
        OperatorSymmetry::NoSymmetry
    }
}

fn sum_or_difference_symmetry(symmetry1: OperatorSymmetry, symmetry2: OperatorSymmetry) -> OperatorSymmetry {
    if symmetry1 == symmetry2 {
        symmetry1
    } else if symmetry1 == OperatorSymmetry::Zero {
        symmetry2
    } else if symmetry2 == OperatorSymmetry::Zero {
        symmetry1
    } else {
        OperatorSymmetry::NoSymmetry
    }
}

impl<'a, 'b> ops::Add<&'b OperatorMatrix> for &'a OperatorMatrix {
    type Output = OperatorMatrix;

    fn add(self, rhs: &'b OperatorMatrix) -> OperatorMatrix {
        let (a, b) = OperatorMatrix::to_common_bases(self, rhs);
        OperatorMatrix::new(
            a.bases.clone(),
            &a.matrix + &b.matrix,
            sum_or_difference_symmetry(a.symmetry, b.symmetry),
        )
    }
}

impl<'a, 'b> ops::Sub<&'b OperatorMatrix> for &'a OperatorMatrix {
    type Output = OperatorMatrix;

    fn sub(self, rhs: &'b OperatorMatrix) -> OperatorMatrix {
        let (a, b) = OperatorMatrix::to_common_bases(self, rhs);
        OperatorMatrix::new(
            a.bases.clone(),
            &a.matrix - &b.matrix,
            sum_or_difference_symmetry(a.symmetry, b.symmetry),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};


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
    fn test_operator_matrix_get_bases() {
        let mut operator_matrix = OperatorMatrix::spin_half_x_operator(0);
        operator_matrix.bases.insert(1, SPIN_HALF_Z_BASIS);
        assert_eq!(operator_matrix.get_bases(), &operator_matrix.bases);
    }

    #[test]
    fn test_operator_matrix_is_valid() {
        let operator_matrix = OperatorMatrix::spin_half_x_operator(0);
        assert!(operator_matrix.is_valid());

        let mut invalid_operator_matrix = operator_matrix.clone();
        invalid_operator_matrix.matrix = Array2::zeros((3, 3));
        assert!(!invalid_operator_matrix.is_valid());

        let mut invalid_operator_matrix = operator_matrix.clone();
        invalid_operator_matrix.symmetry = OperatorSymmetry::AntiHermitian;
        assert!(!invalid_operator_matrix.is_valid());
    }

    #[test]
    fn test_operator_matrix_expand_basis_in_place() {
        let mut bases = Bases::new();
        let old_start_index = 1;
        let old_size = 2;
        bases.insert(0, Basis {
            basis_type: BasisType::Hermitian,
            start_index: old_start_index,
            size: old_size,
        });
        let mut operator_matrix = OperatorMatrix::zero(bases);
        operator_matrix.matrix[[0, 0]] = 1.0.into();
        operator_matrix.matrix[[0, 1]] = 2.0.into();
        operator_matrix.matrix[[1, 0]] = 3.0.into();
        operator_matrix.matrix[[1, 1]] = 4.0.into();
        operator_matrix.symmetry = OperatorSymmetry::NoSymmetry;
        let new_start_index = 0;
        let new_size = 4;
        let original_operator_matrix = operator_matrix.clone();
        operator_matrix.expand_basis_in_place(0, new_start_index, new_size);
        assert_eq!(operator_matrix.matrix.nrows(), new_size);
        assert_eq!(operator_matrix.matrix.ncols(), new_size);
        assert_eq!(operator_matrix.bases.get(&0).unwrap().start_index, new_start_index);
        assert_eq!(operator_matrix.bases.get(&0).unwrap().size, new_size);
        println!("Expanded operator matrix:\n{:?}", operator_matrix.matrix);
        for i in 0..new_size {
            for j in 0..new_size {
                if i >= old_start_index && i < old_start_index + 2 && j >= old_start_index && j < old_start_index + 2 {
                    assert_eq!(operator_matrix.matrix[[i, j]], original_operator_matrix.matrix[[i - old_start_index, j - old_start_index]]);
                } else {
                    assert_eq!(operator_matrix.matrix[[i, j]], 0.0.into());
                }
            }
        }
    }

    #[test]
    fn test_operator_matrix_expand_basis_in_place_multiple_bases() {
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
        let mut operator_matrix = OperatorMatrix {
            matrix: Array2::ones((old_size * old_size, old_size * old_size)),
            bases,
            symmetry: OperatorSymmetry::Hermitian,
        };
        let new_start_index0 = 0;
        let new_size0 = 4;
        let new_start_index1 = 1;
        let new_size1 = 3;
        operator_matrix.expand_basis_in_place(0, new_start_index0, new_size0);
        operator_matrix.expand_basis_in_place(1, new_start_index1, new_size1);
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

    #[test]
    fn test_operator_matrix_tensor_product() {
        let s_x = OperatorMatrix::spin_half_x_operator(0);
        let s_y = OperatorMatrix::spin_half_y_operator(1);
        let p = s_x.tensor_product(&s_y);
        assert_eq!(p.matrix.nrows(), s_x.matrix.nrows() * s_y.matrix.nrows());
        assert_eq!(p.matrix.ncols(), s_x.matrix.ncols() * s_y.matrix.ncols());
        assert_eq!(p.bases.get(&0).unwrap(), s_x.bases.get(&0).unwrap());
        assert_eq!(p.bases.get(&1).unwrap(), s_y.bases.get(&1).unwrap());
        for i_x in 0..2 {
            for i_y in 0..2 {
                let k = p.flat_index(&[i_x, i_y]);
                for j_x in 0..2 {
                    for j_y in 0..2 {
                        let l = p.flat_index(&[j_x, j_y]);
                        assert_eq!(p.matrix[[k, l]], s_x.matrix[[i_x, j_x]] * s_y.matrix[[i_y, j_y]]);
                    }
                }
            }
        }
        let p2 = s_y.tensor_product(&s_x);
        assert_eq!(p2, p);
    }

    #[test]
    fn test_operator_matrix_tensor_product_random_elements() {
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
        let matrix_a = Array2::from_shape_fn((6, 6), |_| {
            Complex::new(rng.gen_range(-1.0_f64..1.0_f64), rng.gen_range(-1.0_f64..1.0_f64))
        });
        let matrix_b = Array2::from_shape_fn((2, 2), |_| {
            Complex::new(rng.gen_range(-1.0_f64..1.0_f64), rng.gen_range(-1.0_f64..1.0_f64))
        });
        let operator_a = OperatorMatrix::new(
            Bases::from([(0, basis_2), (2, basis_3)]),
            matrix_a,
            OperatorSymmetry::NoSymmetry,
        );
        let operator_b = OperatorMatrix::new(
            Bases::from([(1, basis_2)]),
            matrix_b,
            OperatorSymmetry::NoSymmetry,
        );

        let product = operator_a.tensor_product(&operator_b);
        for row in 0..product.matrix.nrows() {
            let product_row_indices = product.decompose_flat_index(row);
            let row_a = operator_a.flat_index(&[product_row_indices[0], product_row_indices[2]]);
            let row_b = operator_b.flat_index(&[product_row_indices[1]]);
            for col in 0..product.matrix.ncols() {
                let product_col_indices = product.decompose_flat_index(col);
                let col_a = operator_a.flat_index(&[product_col_indices[0], product_col_indices[2]]);
                let col_b = operator_b.flat_index(&[product_col_indices[1]]);
                assert_eq!(
                    product.matrix[[row, col]],
                    operator_a.matrix[[row_a, col_a]] * operator_b.matrix[[row_b, col_b]],
                );
            }
        }
    }

    #[test]
    fn test_operator_matrix_tensor_product_panics() {
        let s_x = OperatorMatrix::spin_half_x_operator(0);
        let s_y = OperatorMatrix::spin_half_y_operator(0);
        let result = std::panic::catch_unwind(|| {
            s_x.tensor_product(&s_y);
        });
        assert!(result.is_err()); // This should panic because both operators act on the same basis.
    }

    #[test]
    fn test_to_common_bases_already_equal() {
        let s_x = OperatorMatrix::spin_half_x_operator(0);
        let s_z = OperatorMatrix::spin_half_z_operator(0);
        let (s_x_common, s_z_common) = OperatorMatrix::to_common_bases(&s_x, &s_z);
        assert_eq!(s_x_common, s_x);
        assert_eq!(s_z_common, s_z);
    }

    #[test]
    fn test_to_common_bases_completely_different() {
        let s_x = OperatorMatrix::spin_half_x_operator(0);
        let s_z = OperatorMatrix::spin_half_z_operator(1);
        let (s_x_common, s_z_common) = OperatorMatrix::to_common_bases(&s_x, &s_z);
        assert_eq!(s_x_common.bases, s_z_common.bases);
        assert_eq!(s_x_common.matrix.nrows(), s_x.matrix.nrows() * s_z.matrix.nrows());
        assert_eq!(s_x_common.matrix.ncols(), s_x.matrix.ncols() * s_z.matrix.ncols());
        assert_eq!(s_x_common, s_x.tensor_product(&OperatorMatrix::identity(&s_z.bases)));
        assert_eq!(s_z_common, OperatorMatrix::identity(&s_x.bases).tensor_product(&s_z));
    }

    #[test]
    fn test_to_common_bases_panics() {
        let s_x = OperatorMatrix::spin_half_x_operator(0);
        let ho = harmonic_oscillator_hamiltonian(0, 0.1, 10);
        let result = std::panic::catch_unwind(|| {
            OperatorMatrix::to_common_bases(&s_x, &ho);
        });
        assert!(result.is_err()); // This should panic because the operators act on incompatible bases.
    }

    #[test]
    fn test_matrix_element_bases_matching_exactly() {
        let s_z = OperatorMatrix::spin_half_z_operator(0);
        let left = StateVector::new(s_z.get_bases().clone(),
            Array1::from_vec(vec![Complex::new(0.0, 1.0), Complex::new(2.0, 0.0)]),
        );
        let right = StateVector::new(s_z.get_bases().clone(),
            Array1::from_vec(vec![Complex::new(-1.0, 0.0), Complex::new(0.0, 1.0)]),
        );
        let element = s_z.matrix_element(&left, &right);
        let expected_element = Complex::new(0.0, -1.0) * Complex::new(-1.0, 0.0) - Complex::new(2.0, 0.0) * Complex::new(0.0, 1.0);
        assert_eq!(element, expected_element);
    }

    #[test]
    fn test_matrix_element_bases() {
        let orig_s_z = OperatorMatrix::spin_half_z_operator(0);
        let s_z = orig_s_z.expand_basis(0, 0, 4);
        let left = StateVector::new(orig_s_z.get_bases().clone(),
            Array1::from_vec(vec![Complex::new(0.0, 1.0), Complex::new(2.0, 0.0)]),
        );
        let right = StateVector::new(orig_s_z.get_bases().clone(),
            Array1::from_vec(vec![Complex::new(-1.0, 0.0), Complex::new(0.0, 1.0)]),
        );
        let element = s_z.matrix_element(&left, &right);
        let expected_element = Complex::new(0.0, -1.0) * Complex::new(-1.0, 0.0) - Complex::new(2.0, 0.0) * Complex::new(0.0, 1.0);
        assert_eq!(element, expected_element);
    }

    #[test]
    fn test_matrix_element_bases_incompatible() {
        let s_z = OperatorMatrix::spin_half_z_operator(0);
        let ho = harmonic_oscillator_hamiltonian(0, 0.1, 10);
        let left = StateVector::new(s_z.get_bases().clone(),
            Array1::from_vec(vec![Complex::new(0.0, 1.0), Complex::new(2.0, 0.0)]),
        );
        let right = StateVector::new(ho.get_bases().clone(),
            Array1::from_vec(vec![Complex::new(-1.0, 0.0); 10]),
        );
        let result = std::panic::catch_unwind(|| {
            s_z.matrix_element(&left, &right);
        });
        assert!(result.is_err()); // This should panic because the bases are incompatible.
    }
}
