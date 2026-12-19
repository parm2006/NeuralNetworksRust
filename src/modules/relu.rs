use super::Module;
use crate::tensor::{Tensor, is_grad_enabled};

pub struct Relu {}

impl Relu {
    pub fn new() -> Self {
        Self {}
    }
}

impl Module for Relu {
    fn forward(&self, input: &Tensor) -> Tensor {
        let outputdata: Vec<f32> = input.with_data(|d| d.iter().map(|&x| x.max(0.0)).collect());
        let needs_grad = is_grad_enabled() && input.requires_grad();
        let saved_output = if needs_grad {
            Some(outputdata.clone())
        } else {
            None
        };
        let mut output = Tensor::new(outputdata, input.shape());

        if let Some(outputdata) = saved_output {
            let input_clone = input.clone();
            output.set_autograd(
                vec![input.clone()],
                Box::new(move |grad| {
                    let mut in_grad = grad.to_vec();
                    for (g, &out) in in_grad.iter_mut().zip(outputdata.iter()) {
                        if out == 0.0 {
                            *g = 0.0;
                        }
                    }
                    input_clone.add_grad(&in_grad);
                }),
            );
        }
        output
    }
}
