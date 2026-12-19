use rand::RngExt;
use std::cell::{Cell, RefCell, RefMut};
use std::collections::HashSet;
use std::fmt;
use std::ops::{Add, BitXor, Mul};
use std::rc::Rc;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

struct GradGuard(bool);

impl Drop for GradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|flag| flag.set(self.0));
    }
}

/// Returns whether autograd graph recording is enabled on the current thread.
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|flag| flag.get())
}

/// Runs `f` with autograd graph recording disabled on the current thread.
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let prev = GRAD_ENABLED.with(|flag| flag.replace(false));
    let _guard = GradGuard(prev);
    f()
}

fn transpose_last_two(data: &[f32], shape: &[usize]) -> Vec<f32> {
    let n = shape.len();
    let rows = shape[n - 2];
    let cols = shape[n - 1];
    let mat_size = rows * cols;

    let mut new_data = vec![0.0; data.len()];
    const BLOCK_SIZE: usize = 32; // L1 cache optimization

    for (src_mat, dst_mat) in data
        .chunks_exact(mat_size)
        .zip(new_data.chunks_exact_mut(mat_size))
    {
        for r_block in (0..rows).step_by(BLOCK_SIZE) {
            for c_block in (0..cols).step_by(BLOCK_SIZE) {
                let r_end = (r_block + BLOCK_SIZE).min(rows);
                let c_end = (c_block + BLOCK_SIZE).min(cols);

                for r in r_block..r_end {
                    let r_offset = r * cols;
                    for c in c_block..c_end {
                        dst_mat[c * rows + r] = src_mat[r_offset + c];
                    }
                }
            }
        }
    }
    new_data
}

#[allow(clippy::too_many_arguments)]
fn accumulate_matmul_grad_a(
    s_grad: &mut [f32],
    grad: &[f32],
    o_data: &[f32],
    numbatches: usize,
    a_mat_count: usize,
    b_mat_count: usize,
    m: usize,
    k_dim: usize,
    n: usize,
) {
    let a_stride = m * k_dim;
    let b_stride = k_dim * n;
    let g_stride = m * n;
    for b in 0..numbatches {
        let g_off = b * g_stride;
        let a_off = if a_mat_count > 1 { b * a_stride } else { 0 };
        let b_off = if b_mat_count > 1 { b * b_stride } else { 0 };
        for i in 0..m {
            let g_row = &grad[g_off + i * n..g_off + (i + 1) * n];
            let s_row = &mut s_grad[a_off + i * k_dim..a_off + (i + 1) * k_dim];
            for k in 0..k_dim {
                let o_row = &o_data[b_off + k * n..b_off + (k + 1) * n];
                let mut sum = 0.0;
                for j in 0..n {
                    sum += g_row[j] * o_row[j];
                }
                s_row[k] += sum;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_matmul_grad_b(
    o_grad: &mut [f32],
    s_data: &[f32],
    grad: &[f32],
    numbatches: usize,
    a_mat_count: usize,
    b_mat_count: usize,
    m: usize,
    k_dim: usize,
    n: usize,
) {
    let a_stride = m * k_dim;
    let b_stride = k_dim * n;
    let g_stride = m * n;
    for b in 0..numbatches {
        let g_off = b * g_stride;
        let a_off = if a_mat_count > 1 { b * a_stride } else { 0 };
        let b_off = if b_mat_count > 1 { b * b_stride } else { 0 };
        for i in 0..m {
            let g_row = &grad[g_off + i * n..g_off + (i + 1) * n];
            let s_row = &s_data[a_off + i * k_dim..a_off + (i + 1) * k_dim];
            for k in 0..k_dim {
                let a = s_row[k];
                if a == 0.0 {
                    continue;
                }
                let o_row = &mut o_grad[b_off + k * n..b_off + (k + 1) * n];
                for j in 0..n {
                    o_row[j] += a * g_row[j];
                }
            }
        }
    }
}

pub struct TensorInternal {
    _data: Vec<f32>,
    _shape: Vec<usize>,
    _stride: Vec<usize>,

    // Autograd fields:
    _grad: Vec<f32>,
    _gradfn: Option<Box<dyn Fn(&[f32])>>,
    _parents: Vec<Tensor>,
    _requires_grad: bool,
}

#[derive(Clone)]
pub struct Tensor(pub Rc<RefCell<TensorInternal>>);

impl From<f32> for Tensor {
    fn from(data: f32) -> Self {
        Self(Rc::new(RefCell::new(TensorInternal {
            _data: vec![data],
            _shape: vec![],
            _stride: vec![],
            _grad: vec![],
            _gradfn: None,
            _parents: vec![],
            _requires_grad: false,
        })))
    }
}
impl From<Vec<f32>> for Tensor {
    fn from(data: Vec<f32>) -> Self {
        let shape = vec![data.len()];

        Self(Rc::new(RefCell::new(TensorInternal {
            _data: data,
            _shape: shape,
            _stride: vec![1],
            _grad: vec![],
            _gradfn: None,
            _parents: vec![],
            _requires_grad: false,
        })))
    }
}
impl From<Vec<Vec<f32>>> for Tensor {
    fn from(data: Vec<Vec<f32>>) -> Self {
        if data.is_empty() {
            return Self(Rc::new(RefCell::new(TensorInternal {
                _data: vec![],
                _shape: vec![0, 0],
                _stride: vec![1, 1],
                _grad: vec![],
                _gradfn: None,
                _parents: vec![],
                _requires_grad: false,
            })));
        }

        let cols: usize = data[0].len(); //we know that the first row exists since its past the if
        assert!(
            data.iter().all(|row| row.len() == cols),
            "Dimensions are inconsistent"
        );

        let stride = vec![cols, 1];
        let shape = vec![data.len(), cols];
        let flattened: Vec<f32> = data.into_iter().flatten().collect();
        // stores all the data in row major order( 2d to 1d)

        Self(Rc::new(RefCell::new(TensorInternal {
            _data: flattened,
            _shape: shape,
            _stride: stride,
            _grad: vec![],
            _gradfn: None,
            _parents: vec![],
            _requires_grad: false,
        })))
    }
}

impl Tensor {
    pub(crate) fn set_autograd(&mut self, parents: Vec<Tensor>, gradfn: Box<dyn Fn(&[f32])>) {
        let mut internal = self.0.borrow_mut();
        internal._gradfn = Some(gradfn);
        internal._parents = parents;
        internal._requires_grad = true;
    }

    pub fn zero_grad(&self) {
        let mut internal = self.0.borrow_mut();
        if !internal._requires_grad {
            return;
        }

        if internal._grad.len() != internal._data.len() {
            internal._grad = vec![0.0; internal._data.len()];
        } else {
            internal._grad.fill(0.0);
        }
    }

    pub(crate) fn add_grad(&self, incoming_grad: &[f32]) {
        //inplace update of gradient vector
        let mut internal = self.0.borrow_mut();

        if !internal._requires_grad {
            return;
        }
        assert!(
            internal._data.len() == incoming_grad.len(),
            "Gradient and data dimensions do not match"
        );

        if internal._grad.is_empty() {
            internal._grad = incoming_grad.to_vec()
        } else {
            internal
                ._grad
                .iter_mut()
                .zip(incoming_grad.iter())
                .for_each(|(self_val, other_val)| *self_val += *other_val);
        }
    }

    pub fn numel(&self) -> usize {
        self.0.borrow()._data.len()
    }

    fn _buildtopo(
        node: &Tensor,
        visited: &mut HashSet<*const RefCell<TensorInternal>>,
        topo: &mut Vec<Tensor>,
    ) {
        let ptr = Rc::as_ptr(&node.0);
        if visited.contains(&ptr) {
            return;
        } else {
            visited.insert(ptr);
            let parents = node.0.borrow()._parents.clone();
            for parent in parents {
                Self::_buildtopo(&parent, visited, topo)
            }
            topo.push(node.clone());
        }
    }

    pub fn backward(&self) {
        let mut internal = self.0.borrow_mut();
        if internal._grad.is_empty() {
            internal._grad = vec![1.0; internal._data.len()];
        } else {
            internal._grad.fill(1.0);
        }
        drop(internal);
        let mut visited = HashSet::new();
        let mut topo = Vec::new();
        Self::_buildtopo(self, &mut visited, &mut topo);
        for node in topo.into_iter().rev() {
            let internal = node.0.borrow();
            if let Some(ref f) = internal._gradfn {
                f(&internal._grad);
            }
        }
    }

    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let expected_len: usize = shape.iter().product();

        assert_eq!(
            data.len(),
            expected_len,
            "Data length ({}) does not match the shape {:?}",
            data.len(),
            shape
        );

        if shape.is_empty() {
            return Self(Rc::new(RefCell::new(TensorInternal {
                _data: data,
                _shape: shape,
                _stride: vec![],
                _grad: vec![],
                _gradfn: None,
                _parents: vec![],
                _requires_grad: false,
            })));
        }

        let mut stride = vec![1; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            stride[i] = shape[i + 1] * stride[i + 1];
        }
        Self(Rc::new(RefCell::new(TensorInternal {
            _data: data,
            _shape: shape,
            _stride: stride,
            _grad: vec![],
            _gradfn: None,
            _parents: vec![],
            _requires_grad: false,
        })))
    }

    pub fn random(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        let mut rng = rand::rng();
        let data: Vec<f32> = (0..size).map(|_| rng.random_range(-1.0..1.0)).collect();

        Self::new(data, shape)
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        let data: Vec<f32> = vec![0.0; size];
        Self::new(data, shape)
    }

    pub fn kaiming(shape: Vec<usize>) -> Self {
        //will be used by default to create a linear layer
        assert!(
            shape.len() == 2,
            "shape must be 2-dimensional for kaiming initialization"
        );
        let in_dim: usize = shape[shape.len() - 2];
        let size: usize = shape.iter().product();
        let bound: f32 = (6.0 / in_dim as f32).sqrt();
        let mut rng = rand::rng();
        let data: Vec<f32> = (0..size).map(|_| rng.random_range(-bound..bound)).collect();

        Self::new(data, shape)
    }

    pub fn xavier(shape: Vec<usize>) -> Self {
        
        assert!(
            shape.len() == 2,
            "shape must be 2-dimensional for xavier initialization"
        );
        let in_dim: usize = shape[shape.len() - 2];
        let out_dim: usize = shape[shape.len() - 1];
        let size: usize = shape.iter().product();
        let bound: f32 = (6.0 / (out_dim + in_dim) as f32).sqrt();
        let mut rng = rand::rng();
        let data: Vec<f32> = (0..size).map(|_| rng.random_range(-bound..bound)).collect();

        Self::new(data, shape)
    }

    pub fn requires_grad(&self) -> bool {
        self.0.borrow()._requires_grad
    }

    pub fn with_requires_grad(self) -> Self {
        self.0.borrow_mut()._requires_grad = true;
        self
    }

    pub fn set_requires_grad(&mut self, boolean_value: bool) {
        self.0.borrow_mut()._requires_grad = boolean_value;
    }

    pub fn shape(&self) -> Vec<usize> {
        self.0.borrow()._shape.clone()
    }

    pub fn stride(&self) -> Vec<usize> {
        self.0.borrow()._stride.clone()
    }

    pub fn data(&self) -> Vec<f32> {
        self.0.borrow()._data.clone()
    }

    pub(crate) fn with_data<R>(&self, f: impl FnOnce(&[f32]) -> R) -> R {
        f(&self.0.borrow()._data)
    }

    pub(crate) fn update_with_grad(&self, f: impl FnOnce(&mut [f32], &[f32])) {
        let mut internal = self.0.borrow_mut();
        if internal._requires_grad && !internal._grad.is_empty() {
            let TensorInternal { _data, _grad, .. } = &mut *internal;
            f(_data, _grad);
        }
    }

    pub fn set_data(&self, new_data: Vec<f32>) {
        self.0.borrow_mut()._data = new_data;
    }

    pub fn grad(&self) -> Option<Vec<f32>> {
        let internal = self.0.borrow();
        if internal._requires_grad && !internal._grad.is_empty() {
            Some(internal._grad.clone())
        } else {
            None
        }
    }

    pub fn t(&self) -> Self {
        let s = self.0.borrow();
        let n = s._shape.len();
        assert!(
            n >= 2,
            "transpose requires at least 2 dimensions, got {:?}",
            s._shape
        );

        let mut new_shape = s._shape.clone();
        new_shape.swap(n - 2, n - 1);
        let new_data = transpose_last_two(&s._data, &s._shape);
        let needs_grad = is_grad_enabled() && s._requires_grad;
        drop(s);

        let mut output = Tensor::new(new_data, new_shape.clone());
        if needs_grad {
            let s_clone = self.clone();
            output.set_autograd(
                vec![self.clone()],
                Box::new(move |grad| {
                    let grad_t = transpose_last_two(grad, &new_shape);
                    s_clone.add_grad(&grad_t);
                }),
            );
        }
        output
    }

    pub fn item(&self) -> f32 {
        let internal = self.0.borrow();
        assert!(
            internal._data.len() == 1,
            "Expected 1 element, got {}",
            internal._data.len()
        );
        internal._data[0]
    }
    pub fn item_mut(&self) -> RefMut<'_, f32> {
        let internal = self.0.borrow_mut();
        assert!(
            internal._data.len() == 1,
            "Expected 1 element, got {}",
            internal._data.len()
        );
        RefMut::map(internal, |i| &mut i._data[0])
    }
    pub fn at(&self, indices: &[usize]) -> f32 {
        let internal = self.0.borrow();
        assert!(
            indices.len() == internal._shape.len(),
            "Expected {} indices, got {}",
            internal._shape.len(),
            indices.len()
        );
        for (&idx, &dim) in indices.iter().zip(internal._shape.iter()) {
            assert!(idx < dim, "Index out of bounds");
        }

        let flat_index: usize = indices
            .iter()
            .zip(&internal._stride)
            .map(|(idx, stride)| idx * stride)
            .sum();

        internal._data[flat_index]
    }
    pub fn at_mut(&self, indices: &[usize]) -> RefMut<'_, f32> {
        let internal = self.0.borrow_mut();
        assert!(
            indices.len() == internal._shape.len(),
            "Expected {} indices, got {}",
            internal._shape.len(),
            indices.len()
        );
        for (&idx, &dim) in indices.iter().zip(internal._shape.iter()) {
            assert!(idx < dim, "Index out of bounds");
        }

        let flat_index: usize = indices
            .iter()
            .zip(&internal._stride)
            .map(|(idx, stride)| idx * stride)
            .sum();

        RefMut::map(internal, move |i| &mut i._data[flat_index])
    }

    fn fmt_recurse(&self, f: &mut fmt::Formatter<'_>, dim: usize, offset: usize) -> fmt::Result {
        let internal = self.0.borrow();
        //base case
        if internal._shape.is_empty() {
            return write!(f, "{}", internal._data[0]); //since the shape is empty, there is no shape its just a point
        }

        if internal._shape.len() - 1 == dim {
            //we are at the inner most level of the tensor
            write!(f, "[")?;
            for i in 0..internal._shape[dim] {
                if i > 0 {
                    write!(f, ",")?;
                }
                write!(f, "{}", internal._data[offset + i * internal._stride[dim]])?;
            }
            return write!(f, "]");
        }
        write!(f, "[")?;
        for i in 0..internal._shape[dim] {
            if i > 0 {
                write!(f, ",")?;

                if internal._shape.len() - 1 - dim > 1 {
                    write!(f, "\n")?;
                }
                write!(f, "\n")?;
                for _ in 0..=dim {
                    write!(f, " ")?;
                }
            }
            let next_off = offset + i * internal._stride[dim];
            self.fmt_recurse(f, dim + 1, next_off)?;
        }
        return write!(f, "]");
    }
}
impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let internal = self.0.borrow();
        if internal._data.is_empty() {
            return write!(f, "[]");
        }
        drop(internal);
        self.fmt_recurse(f, 0, 0)
    }
}

impl Add<&Tensor> for &Tensor {
    type Output = Tensor;
    fn add(self, other: &Tensor) -> Self::Output {
        let s = self.0.borrow();
        let o = other.0.borrow();
        // 1. Identical shapes: standard element-wise addition
        if s._shape == o._shape {
            let new_data: Vec<f32> = s._data.iter().zip(&o._data).map(|(a, b)| a + b).collect();

            let shape = s._shape.clone();
            let needs_grad = is_grad_enabled() && (s._requires_grad || o._requires_grad);
            drop(s);
            drop(o);
            let mut output = Tensor::new(new_data, shape);
            if needs_grad {
                let s_clone = self.clone();
                let o_clone = other.clone();
                output.set_autograd(
                    vec![self.clone(), other.clone()],
                    Box::new(move |grad| {
                        s_clone.add_grad(grad);
                        o_clone.add_grad(grad);
                    }),
                );
            }

            return output;
        }
        //this means other is the smaller (bias) and self is the batches tensor that needs bias added to each level
        if s._shape.len() > o._shape.len() && s._shape.ends_with(&o._shape) {
            let newdata: Vec<f32> = s
                ._data
                .iter()
                .zip(o._data.iter().cycle())
                .map(|(a, b)| a + b)
                .collect();
            let shape = s._shape.clone();
            let o_len = o._data.len();
            let needs_grad = is_grad_enabled() && (s._requires_grad || o._requires_grad);
            drop(s);
            drop(o);
            let mut output = Tensor::new(newdata, shape);
            if needs_grad {
                let s_clone = self.clone();
                let o_clone = other.clone();
                output.set_autograd(
                    vec![self.clone(), other.clone()],
                    Box::new(move |grad| {
                        s_clone.add_grad(grad);

                        if o_clone.requires_grad() {
                            let mut o_grad = vec![0.0; o_len];
                            for (i, &g) in grad.iter().enumerate() {
                                o_grad[i % o_len] += g;
                            }
                            o_clone.add_grad(&o_grad);
                        }
                    }),
                );
            }
            return output;
        } else if o._shape.len() > s._shape.len() && o._shape.ends_with(&s._shape) {
            drop(s);
            drop(o);
            return other + self; //other way around ez
        } else {
            panic!(
                "Error! Can not add tensors of different shapes: {:?} vs {:?}",
                s._shape, o._shape
            );
        }
    }
}
impl Add<Tensor> for Tensor {
    type Output = Tensor;
    fn add(self, other: Tensor) -> Self::Output {
        &self + &other
    }
}
impl Add<&Tensor> for Tensor {
    type Output = Tensor;
    fn add(self, other: &Tensor) -> Self::Output {
        &self + other
    }
}
impl Add<Tensor> for &Tensor {
    type Output = Tensor;
    fn add(self, other: Tensor) -> Self::Output {
        self + &other
    }
}
impl Add<f32> for &Tensor {
    type Output = Tensor;
    fn add(self, scalar: f32) -> Self::Output {
        let s = self.0.borrow();
        let new_data: Vec<f32> = s._data.iter().map(|a| a + scalar).collect();
        let shape = s._shape.clone();
        let needs_grad = is_grad_enabled() && s._requires_grad;
        drop(s);
        let mut output = Tensor::new(new_data, shape);
        if needs_grad {
            let s_clone = self.clone();
            output.set_autograd(
                vec![self.clone()],
                Box::new(move |grad| {
                    s_clone.add_grad(grad);
                }),
            );
        }
        output
    }
}
impl Add<&Tensor> for f32 {
    type Output = Tensor;
    fn add(self, other: &Tensor) -> Self::Output {
        other + self
    }
}
impl Add<f32> for Tensor {
    type Output = Tensor;
    fn add(self, scalar: f32) -> Self::Output {
        &self + scalar
    }
}
impl Add<Tensor> for f32 {
    type Output = Tensor;
    fn add(self, other: Tensor) -> Self::Output {
        &other + self
    }
}

//element wise multiplication
impl BitXor<&Tensor> for &Tensor {
    type Output = Tensor;
    fn bitxor(self, other: &Tensor) -> Tensor {
        let s = self.0.borrow();
        let o = other.0.borrow();
        assert_eq!(
            s._shape, o._shape,
            "Error! Can not perform element-wise multiplication on tensors of different shapes: {:?} vs {:?}",
            s._shape, o._shape
        );

        let new_data: Vec<f32> = s._data.iter().zip(&o._data).map(|(a, b)| a * b).collect();
        let shape = s._shape.clone();
        let needs_grad = is_grad_enabled() && (s._requires_grad || o._requires_grad);
        drop(s);
        drop(o);

        let mut output = Tensor::new(new_data, shape);
        if needs_grad {
            let s_clone = self.clone();
            let o_clone = other.clone();
            output.set_autograd(
                vec![self.clone(), other.clone()],
                Box::new(move |grad| {
                    let s_req = s_clone.requires_grad();
                    let o_req = o_clone.requires_grad();

                    if s_req && o_req {
                        // Both need grad: Single loop pass!
                        let s = s_clone.0.borrow();
                        let o = o_clone.0.borrow();

                        let mut s_grad = Vec::with_capacity(grad.len());
                        let mut o_grad = Vec::with_capacity(grad.len());

                        for i in 0..grad.len() {
                            let g = grad[i];
                            s_grad.push(g * o._data[i]);
                            o_grad.push(g * s._data[i]);
                        }

                        // Drop borrows before calling add_grad
                        drop(s);
                        drop(o);

                        s_clone.add_grad(&s_grad);
                        o_clone.add_grad(&o_grad);
                    } else if s_req {
                        // Only self needs grad: only borrow `other`
                        let o = o_clone.0.borrow();
                        let s_grad: Vec<f32> = grad
                            .iter()
                            .zip(o._data.iter())
                            .map(|(&g, &other_val)| g * other_val)
                            .collect();
                        drop(o);
                        s_clone.add_grad(&s_grad);
                    } else if o_req {
                        // Only other needs grad: only borrow `self`
                        let s = s_clone.0.borrow();
                        let o_grad: Vec<f32> = grad
                            .iter()
                            .zip(s._data.iter())
                            .map(|(&g, &self_val)| g * self_val)
                            .collect();
                        drop(s);
                        o_clone.add_grad(&o_grad);
                    }
                }),
            );
        }

        output
    }
}
impl BitXor<Tensor> for &Tensor {
    type Output = Tensor;
    fn bitxor(self, other: Tensor) -> Tensor {
        self ^ &other
    }
}
impl BitXor<&Tensor> for Tensor {
    type Output = Tensor;
    fn bitxor(self, other: &Tensor) -> Tensor {
        &self ^ other
    }
}
impl BitXor<Tensor> for Tensor {
    type Output = Tensor;
    fn bitxor(self, other: Tensor) -> Tensor {
        &self ^ &other
    }
}

//matmul
impl Mul<&Tensor> for &Tensor {
    type Output = Tensor; //TODO gradfn vvv
    fn mul(self, other: &Tensor) -> Tensor {
        let s = self.0.borrow();
        let o = other.0.borrow();
        if s._shape.is_empty() || o._shape.is_empty() {
            panic!(
                "Error! Can not perform matmul on 0D tensors: {:?} vs {:?}",
                s._shape, o._shape
            );
        }
        if s._shape.len() == 1 && o._shape.len() == 1 {
            assert!(
                s._shape == o._shape,
                "Error! Can not perform matmul on tensors of different shapes: {:?} vs {:?}",
                s._shape,
                o._shape
            );
            let dotproduct: f32 = s._data.iter().zip(&o._data).map(|(a, b)| a * b).sum();
            let needs_grad = is_grad_enabled() && (s._requires_grad || o._requires_grad);
            drop(s);
            drop(o);
            let mut output = Tensor::new(vec![dotproduct], vec![1]);
            if needs_grad {
                let s_clone = self.clone();
                let o_clone = other.clone();
                output.set_autograd(
                    vec![self.clone(), other.clone()],
                    Box::new(move |grad| {
                        let s_req = s_clone.requires_grad();
                        let o_req = o_clone.requires_grad();

                        if s_req && o_req {
                            //Both need gradient updates
                            let s = s_clone.0.borrow();
                            let o = o_clone.0.borrow();

                            let len = s._data.len();
                            let mut s_grad = Vec::with_capacity(len);
                            let mut o_grad = Vec::with_capacity(len);

                            let g = grad[0]; //since 1dx1d is a scalar, grad is 1 element
                            for i in 0..len {
                                s_grad.push(g * o._data[i]);
                                o_grad.push(g * s._data[i]);
                            }
                            drop(s);
                            drop(o);

                            s_clone.add_grad(&s_grad);
                            o_clone.add_grad(&o_grad);
                        } else if s_req {
                            let o = o_clone.0.borrow();

                            let len = o._data.len();
                            let mut s_grad = Vec::with_capacity(len);
                            let g = grad[0]; //since 1dx1d is a scalar, grad is 1 element
                            for i in 0..len {
                                s_grad.push(g * o._data[i]);
                            }
                            drop(o);
                            s_clone.add_grad(&s_grad);
                        } else if o_req {
                            let s = s_clone.0.borrow();

                            let len = s._data.len();
                            let mut o_grad = Vec::with_capacity(len);
                            let g = grad[0]; //since 1dx1d is a scalar, grad is 1 element
                            for i in 0..len {
                                o_grad.push(g * s._data[i]);
                            }
                            drop(s);
                            o_clone.add_grad(&o_grad);
                        }
                    }),
                );
            }
            return output;
        }
        //calculating the output shape (and validity check)
        let mut a_shape = s._shape.clone();
        let mut b_shape = o._shape.clone();
        let mut a_is_1D: bool = false;
        let mut b_is_1D: bool = false;

        if s._shape.len() == 1 {
            a_is_1D = true;
            a_shape.insert(0, 1);
        }
        if o._shape.len() == 1 {
            b_is_1D = true;
            b_shape.push(1);
        }

        let self_cols = a_shape[a_shape.len() - 1];
        let self_rows = a_shape[a_shape.len() - 2];
        let other_rows = b_shape[b_shape.len() - 2];
        let other_cols = b_shape[b_shape.len() - 1];
        assert!(
            self_cols == other_rows,
            "Error! Can not perform matmul on tensors of different shapes: {:?} vs {:?}",
            a_shape,
            b_shape
        );

        let mut outbatch = vec![];

        let mut batch_a = a_shape[0..a_shape.len() - 2].to_vec();
        batch_a.reverse();
        let mut batch_b = b_shape[0..b_shape.len() - 2].to_vec();
        batch_b.reverse();

        for i in 0..batch_a.len().max(batch_b.len()) {
            let a_i = if i < batch_a.len() { batch_a[i] } else { 1 };
            let b_i = if i < batch_b.len() { batch_b[i] } else { 1 };

            if a_i == b_i || a_i == 1 || b_i == 1 {
                outbatch.push(a_i.max(b_i));
            } else {
                panic!(
                    "Error! Can not perform matmul on tensors of different shapes: {:?} vs {:?}",
                    a_shape, b_shape
                );
            }
        }

        //reconstructing output shape
        outbatch.reverse();
        let numbatches = outbatch.iter().product();
        if !a_is_1D {
            outbatch.push(self_rows);
        }
        if !b_is_1D {
            outbatch.push(other_cols);
        }

        let outshape = outbatch;

        let a_mat_count = batch_a.iter().product::<usize>();
        let b_mat_count = batch_b.iter().product::<usize>();

        let mut out_data: Vec<f32> = vec![0.0f32; numbatches * (self_rows * other_cols)];
        for b in 0..numbatches {
            let out_offset: usize = b * (self_rows * other_cols);
            let a_off = if a_mat_count > 1 {
                b * self_rows * self_cols
            } else {
                0
            };
            let b_off = if b_mat_count > 1 {
                b * other_rows * other_cols
            } else {
                0
            };
            for i in 0..self_rows {
                let outoff = out_offset + i * other_cols;
                for k in 0..self_cols {
                    let aval = s._data[a_off + i * self_cols + k];
                    if aval == 0.0 {
                        continue; //optimzation to skip if an element is 0
                    }
                    let b_offset = b_off + k * other_cols;
                    for j in 0..other_cols {
                        out_data[outoff + j] += aval * o._data[b_offset + j];
                    }
                }
            }
        }

        let track_grad = is_grad_enabled() && (s._requires_grad || o._requires_grad);
        drop(s);
        drop(o);
        let mut output = Tensor::new(out_data, outshape);

        if track_grad {
            let s_clone = self.clone();
            let o_clone = other.clone();
            output.set_autograd(
                vec![self.clone(), other.clone()],
                Box::new(move |grad| {
                    let s_req = s_clone.requires_grad();
                    let o_req = o_clone.requires_grad();
                    if !s_req && !o_req {
                        return;
                    }

                    if Rc::ptr_eq(&s_clone.0, &o_clone.0) {
                        let mut combined = vec![0.0; s_clone.numel()];
                        {
                            let data = s_clone.0.borrow();
                            if s_req {
                                accumulate_matmul_grad_a(
                                    &mut combined,
                                    grad,
                                    &data._data,
                                    numbatches,
                                    a_mat_count,
                                    b_mat_count,
                                    self_rows,
                                    self_cols,
                                    other_cols,
                                );
                            }
                            if o_req {
                                accumulate_matmul_grad_b(
                                    &mut combined,
                                    &data._data,
                                    grad,
                                    numbatches,
                                    a_mat_count,
                                    b_mat_count,
                                    self_rows,
                                    self_cols,
                                    other_cols,
                                );
                            }
                        }
                        s_clone.add_grad(&combined);
                        return;
                    }

                    // s_grad = grad * other^T (accumulated directly into s._grad)
                    if s_req {
                        let mut s_int = s_clone.0.borrow_mut();
                        let s_len = s_int._data.len();
                        if s_int._grad.is_empty() {
                            s_int._grad.resize(s_len, 0.0);
                        }
                        let o_int = o_clone.0.borrow();
                        accumulate_matmul_grad_a(
                            &mut s_int._grad,
                            grad,
                            &o_int._data,
                            numbatches,
                            a_mat_count,
                            b_mat_count,
                            self_rows,
                            self_cols,
                            other_cols,
                        );
                    }

                    // o_grad = self^T * grad (accumulated directly into o._grad)
                    if o_req {
                        let mut o_int = o_clone.0.borrow_mut();
                        let o_len = o_int._data.len();
                        if o_int._grad.is_empty() {
                            o_int._grad.resize(o_len, 0.0);
                        }
                        let s_int = s_clone.0.borrow();
                        accumulate_matmul_grad_b(
                            &mut o_int._grad,
                            &s_int._data,
                            grad,
                            numbatches,
                            a_mat_count,
                            b_mat_count,
                            self_rows,
                            self_cols,
                            other_cols,
                        );
                    }
                }),
            );
        }
        output
    }
}
//matmul
impl Mul<Tensor> for Tensor {
    type Output = Tensor;
    fn mul(self, other: Tensor) -> Tensor {
        &self * &other
    }
}

// scalar multiplication
impl Mul<f32> for &Tensor {
    type Output = Tensor;
    fn mul(self, other: f32) -> Tensor {
        other * self
    }
}
impl Mul<&Tensor> for f32 {
    type Output = Tensor;
    fn mul(self, other: &Tensor) -> Tensor {
        let o = other.0.borrow();
        let new_data: Vec<f32> = o._data.iter().map(|a| a * self).collect();
        let shape = o._shape.clone();
        let needs_grad = is_grad_enabled() && o._requires_grad;
        drop(o);
        let mut output = Tensor::new(new_data, shape);
        if needs_grad {
            let o_clone = other.clone();
            output.set_autograd(
                vec![other.clone()],
                Box::new(move |grad| {
                    let o_grad: Vec<f32> = grad.iter().map(|&g| g * self).collect();
                    o_clone.add_grad(&o_grad);
                }),
            );
        }
        output
    }
}
impl Mul<f32> for Tensor {
    type Output = Tensor;
    fn mul(self, other: f32) -> Tensor {
        other * &self
    }
}
impl Mul<Tensor> for f32 {
    type Output = Tensor;
    fn mul(self, other: Tensor) -> Tensor {
        self * &other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() <= tol, "index {i}: {a} vs {e}");
        }
    }

    #[test]
    fn no_grad_disables_recording_nests_and_recovers_on_panic() {
        assert!(is_grad_enabled());
        let a = Tensor::from(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).with_requires_grad();
        let b = Tensor::from(vec![vec![5.0, 6.0], vec![7.0, 8.0]]).with_requires_grad();

        let out = no_grad(|| {
            assert!(!is_grad_enabled());
            let inner = no_grad(|| {
                assert!(!is_grad_enabled());
                &a * &b
            });
            assert!(!is_grad_enabled());
            inner + &b
        });

        assert!(is_grad_enabled());
        assert!(!out.requires_grad());
        assert!(out.0.borrow()._gradfn.is_none());
        assert!(out.0.borrow()._parents.is_empty());
        out.backward();
        assert!(a.grad().is_none());
        assert!(b.grad().is_none());

        let panicked = std::panic::catch_unwind(|| {
            no_grad(|| panic!("boom"));
        });
        assert!(panicked.is_err());
        assert!(is_grad_enabled());
    }

    #[test]
    fn matmul_backward_self_and_batched_broadcast() {
        // d/dA sum(A * A) = A^T * 1 + 1 * A^T
        let a = Tensor::from(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).with_requires_grad();
        let ones_col = Tensor::from(vec![vec![1.0], vec![1.0]]);
        let ones_row = Tensor::from(vec![vec![1.0, 1.0]]);
        let loss = &ones_row * &(&(&a * &a) * &ones_col);
        loss.backward();
        // A = [[1,2],[3,4]], d/dA sum(A*A) = G*A^T + A^T*G = [[3,7],[3,7]] + [[4,4],[6,6]] = [[7,11],[9,13]]
        assert_close(&a.grad().unwrap(), &[7.0, 11.0, 9.0, 13.0], 1e-4);

        // 3D [2, 2, 2] * 2D [2, 2] broadcast: weight grad reduces over batch dim
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 2, 2])
            .with_requires_grad();
        let w = Tensor::from(vec![vec![1.0, 0.0], vec![0.0, 1.0]]).with_requires_grad();
        let y = &x * &w;
        // Manually seed upstream grad = all 1s
        y.backward();
        // dW[k, j] = sum_{b, i} x[b, i, k] * 1 = [1+3+5+7, 2+4+6+8] repeated across j
        assert_close(&w.grad().unwrap(), &[16.0, 16.0, 20.0, 20.0], 1e-4);
        // dX[b, i, k] = sum_j 1 * W[k, j] = [1, 1] everywhere
        assert_close(&x.grad().unwrap(), &[1.0; 8], 1e-4);

        // 2D [2, 2] * 3D [2, 2, 2] broadcast: left operand grad reduces over batch dim
        let l = Tensor::from(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).with_requires_grad();
        let r = Tensor::new(vec![1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0], vec![2, 2, 2])
            .with_requires_grad();
        let z = &l * &r;
        z.backward();
        // dL[i, k] = sum_{b, j} R[b, k, j] = [1+2, 1+2] per row
        assert_close(&l.grad().unwrap(), &[3.0, 3.0, 3.0, 3.0], 1e-4);
        // dR[b, k, j] = sum_i L[i, k] = [4, 4, 6, 6] per batch
        assert_close(&r.grad().unwrap(), &[4.0, 4.0, 6.0, 6.0, 4.0, 4.0, 6.0, 6.0], 1e-4);
    }

    #[test]
    fn dot_1d_backward_one_sided_requires_grad() {
        // Right operand only (previously panicked because loop ran 0..grad.len() == 1)
        let a = Tensor::from(vec![1.0, 2.0, 3.0]);
        let b = Tensor::from(vec![4.0, 5.0, 6.0]).with_requires_grad();
        let dot = &a * &b;
        dot.backward();
        assert!(a.grad().is_none());
        assert_close(&b.grad().unwrap(), &[1.0, 2.0, 3.0], 1e-4);

        // Left operand only
        let c = Tensor::from(vec![2.0, -3.0, 4.0]).with_requires_grad();
        let d = Tensor::from(vec![5.0, 6.0, 7.0]);
        let dot2 = &c * &d;
        dot2.backward();
        assert!(d.grad().is_none());
        assert_close(&c.grad().unwrap(), &[5.0, 6.0, 7.0], 1e-4);
    }

    #[test]
    fn optimizers_update_parameters_in_place() {
        use crate::optim::{AdamW, Optimizer, SGD};

        let p_sgd = Tensor::from(vec![1.0, -2.0]).with_requires_grad();
        p_sgd.add_grad(&[0.5, -1.0]);
        let mut sgd = SGD::new(vec![("w".into(), p_sgd.clone())], 0.1);
        sgd.step();
        assert_close(&p_sgd.data(), &[0.95, -1.9], 1e-6);

        // Single AdamW step with lr=0.1, wd=0.01, beta1=0.9, beta2=0.999, eps=1e-8
        // For t=1: m_hat = g, v_hat = g^2, so step = w - lr*wd*w - lr * g / (|g| + eps)
        let p_adam = Tensor::from(vec![2.0, -4.0]).with_requires_grad();
        p_adam.add_grad(&[0.5, -2.0]);
        let mut adamw = AdamW::new(vec![("w".into(), p_adam.clone())], 0.1);
        adamw.step();
        let expected0 = 2.0 - 0.1 * 0.01 * 2.0 - 0.1 * 0.5 / (0.5 + 1e-8);
        let expected1 = -4.0 - 0.1 * 0.01 * (-4.0) - 0.1 * (-2.0) / (2.0 + 1e-8);
        assert_close(&p_adam.data(), &[expected0, expected1], 1e-5);
    }
}
