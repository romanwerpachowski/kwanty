use ndarray::Array1;

pub fn compute_momentum_grid(n: usize, dk: f64) -> Array1<f64> {
    let mut k = Array1::<f64>::zeros(n);
    let half_n = n / 2;
    for i in 0..n {
        if i <= half_n {
            k[i] = i as f64 * dk;
        } else {
            k[i] = (i as f64 - n as f64) * dk;
        }
    }
    k
}
