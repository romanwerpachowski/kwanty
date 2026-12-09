/// Abstract interface for a basis representation of quantum states and operators.
pub trait BasisRepresentation {
    /// Returns the size of the tensor product basis.
    fn basis_size(&self) -> usize;

    /// Checks if the basis representation is valid.
    fn is_valid(&self) -> bool;
}