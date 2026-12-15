//! LUT / binarization operator kernels and the Adam update kernel.
//!
//! Each wrapper is a unit that can later be replaced by a Rust implementation
//! (e.g. NVIDIA cuda-oxide) without changing its callers.

#[link(name = "bb5_cuda_kernels", kind = "static")]
unsafe extern "C" {
    fn bb5_real_to_binary_forward_f32(
        input: *const f32,
        input_stride: u64,
        output: *mut f32,
        output_stride: u64,
        frames: u64,
        nodes: u64,
        modulation_size: u64,
        threshold: f32,
    ) -> i32;
    fn bb5_real_to_binary_forward_bit(
        input: *const f32,
        input_stride: u64,
        output: *mut u8,
        output_stride: u64,
        frames: u64,
        nodes: u64,
        modulation_size: u64,
        threshold: f32,
    ) -> i32;
    fn bb5_real_to_binary_backward_f32(
        grad_output: *const f32,
        grad_output_stride: u64,
        grad_input: *mut f32,
        grad_input_stride: u64,
        frames: u64,
        nodes: u64,
        modulation_size: u64,
    ) -> i32;
    fn bb5_binary_to_real_forward_f32(
        input: *const f32,
        input_stride: u64,
        output: *mut f32,
        output_stride: u64,
        frames: u64,
        nodes: u64,
        integration_size: u64,
        negative: f32,
        positive: f32,
    ) -> i32;
    fn bb5_binary_to_real_forward_bit(
        input: *const u8,
        input_stride: u64,
        output: *mut f32,
        output_stride: u64,
        frames: u64,
        nodes: u64,
        integration_size: u64,
        negative: f32,
        positive: f32,
    ) -> i32;
    fn bb5_binary_to_real_backward_f32(
        grad_output: *const f32,
        grad_output_stride: u64,
        grad_input: *mut f32,
        grad_input_stride: u64,
        frames: u64,
        nodes: u64,
        integration_size: u64,
    ) -> i32;
    fn bb5_average_lut_forward_f32(
        input: *const f32,
        input_stride: u64,
        output: *mut f32,
        output_stride: u64,
        frames: u64,
        input_nodes: u64,
        output_nodes: u64,
    ) -> i32;
    fn bb5_average_lut_forward_bit(
        input: *const u8,
        input_stride: u64,
        output: *mut u8,
        output_stride: u64,
        frames: u64,
        input_nodes: u64,
        output_nodes: u64,
    ) -> i32;
    fn bb5_average_lut_backward_f32(
        grad_output: *const f32,
        grad_output_stride: u64,
        grad_input: *mut f32,
        grad_input_stride: u64,
        frames: u64,
        input_nodes: u64,
        output_nodes: u64,
    ) -> i32;
    fn bb5_lut_forward_f32(
        input: *const f32,
        input_stride: u64,
        connection_indices: *const i32,
        table: *const f32,
        table_size: u64,
        lut_input_size: u64,
        output: *mut f32,
        output_stride: u64,
        frames: u64,
        outputs: u64,
        threshold: f32,
        seed: u64,
        random_connection: i32,
        binarize: i32,
    ) -> i32;
    fn bb5_lut_forward_bit(
        input: *const u8,
        input_stride: u64,
        connection_indices: *const i32,
        table: *const f32,
        table_size: u64,
        lut_input_size: u64,
        output: *mut u8,
        output_stride: u64,
        frames: u64,
        outputs: u64,
        threshold: f32,
        binarize: i32,
    ) -> i32;
    fn bb5_lut_backward_f32(
        input: *const f32,
        input_stride: u64,
        connection_indices: *const i32,
        input_nodes: u64,
        grad_output: *const f32,
        grad_stride: u64,
        grad_table: *mut f32,
        table_size: u64,
        lut_input_size: u64,
        grad_input: *mut f32,
        grad_input_stride: u64,
        frames: u64,
        outputs: u64,
        threshold: f32,
        seed: u64,
        random_connection: i32,
    ) -> i32;
    fn bb5_lut_backward_bit(
        input: *const u8,
        input_stride: u64,
        connection_indices: *const i32,
        input_nodes: u64,
        grad_output: *const f32,
        grad_stride: u64,
        grad_table: *mut f32,
        table_size: u64,
        lut_input_size: u64,
        grad_input: *mut f32,
        grad_input_stride: u64,
        frames: u64,
        outputs: u64,
    ) -> i32;
    fn bb5_adam_update_f32(
        table: *mut f32,
        gradient: *mut f32,
        first_moment: *mut f32,
        second_moment: *mut f32,
        size: u64,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        correction1: f32,
        correction2: f32,
        epsilon: f32,
    ) -> i32;
}

pub fn real_to_binary_forward(
    input: *const f32,
    input_stride: usize,
    output: *mut f32,
    output_stride: usize,
    frames: usize,
    nodes: usize,
    modulation_size: usize,
    threshold: f32,
) -> i32 {
    unsafe {
        bb5_real_to_binary_forward_f32(
            input,
            input_stride as u64,
            output,
            output_stride as u64,
            frames as u64,
            nodes as u64,
            modulation_size as u64,
            threshold,
        )
    }
}

pub fn real_to_binary_forward_bit(
    input: *const f32,
    input_stride: usize,
    output: *mut u8,
    output_stride: usize,
    frames: usize,
    nodes: usize,
    modulation_size: usize,
    threshold: f32,
) -> i32 {
    unsafe {
        bb5_real_to_binary_forward_bit(
            input,
            input_stride as u64,
            output,
            output_stride as u64,
            frames as u64,
            nodes as u64,
            modulation_size as u64,
            threshold,
        )
    }
}

pub fn real_to_binary_backward(
    grad_output: *const f32,
    grad_output_stride: usize,
    grad_input: *mut f32,
    grad_input_stride: usize,
    frames: usize,
    nodes: usize,
    modulation_size: usize,
) -> i32 {
    unsafe {
        bb5_real_to_binary_backward_f32(
            grad_output,
            grad_output_stride as u64,
            grad_input,
            grad_input_stride as u64,
            frames as u64,
            nodes as u64,
            modulation_size as u64,
        )
    }
}

pub fn binary_to_real_forward(
    input: *const f32,
    input_stride: usize,
    output: *mut f32,
    output_stride: usize,
    frames: usize,
    nodes: usize,
    integration_size: usize,
    negative: f32,
    positive: f32,
) -> i32 {
    unsafe {
        bb5_binary_to_real_forward_f32(
            input,
            input_stride as u64,
            output,
            output_stride as u64,
            frames as u64,
            nodes as u64,
            integration_size as u64,
            negative,
            positive,
        )
    }
}

pub fn binary_to_real_forward_bit(
    input: *const u8,
    input_stride: usize,
    output: *mut f32,
    output_stride: usize,
    frames: usize,
    nodes: usize,
    integration_size: usize,
    negative: f32,
    positive: f32,
) -> i32 {
    unsafe {
        bb5_binary_to_real_forward_bit(
            input,
            input_stride as u64,
            output,
            output_stride as u64,
            frames as u64,
            nodes as u64,
            integration_size as u64,
            negative,
            positive,
        )
    }
}

pub fn binary_to_real_backward(
    grad_output: *const f32,
    grad_output_stride: usize,
    grad_input: *mut f32,
    grad_input_stride: usize,
    frames: usize,
    nodes: usize,
    integration_size: usize,
) -> i32 {
    unsafe {
        bb5_binary_to_real_backward_f32(
            grad_output,
            grad_output_stride as u64,
            grad_input,
            grad_input_stride as u64,
            frames as u64,
            nodes as u64,
            integration_size as u64,
        )
    }
}

pub fn average_lut_forward(
    input: *const f32,
    input_stride: usize,
    output: *mut f32,
    output_stride: usize,
    frames: usize,
    input_nodes: usize,
    output_nodes: usize,
) -> i32 {
    unsafe {
        bb5_average_lut_forward_f32(
            input,
            input_stride as u64,
            output,
            output_stride as u64,
            frames as u64,
            input_nodes as u64,
            output_nodes as u64,
        )
    }
}

pub fn average_lut_forward_bit(
    input: *const u8,
    input_stride: usize,
    output: *mut u8,
    output_stride: usize,
    frames: usize,
    input_nodes: usize,
    output_nodes: usize,
) -> i32 {
    unsafe {
        bb5_average_lut_forward_bit(
            input,
            input_stride as u64,
            output,
            output_stride as u64,
            frames as u64,
            input_nodes as u64,
            output_nodes as u64,
        )
    }
}

pub fn average_lut_backward(
    grad_output: *const f32,
    grad_output_stride: usize,
    grad_input: *mut f32,
    grad_input_stride: usize,
    frames: usize,
    input_nodes: usize,
    output_nodes: usize,
) -> i32 {
    unsafe {
        bb5_average_lut_backward_f32(
            grad_output,
            grad_output_stride as u64,
            grad_input,
            grad_input_stride as u64,
            frames as u64,
            input_nodes as u64,
            output_nodes as u64,
        )
    }
}

pub fn forward(
    input: *const f32,
    input_stride: usize,
    connection_indices: *const i32,
    table: *const f32,
    table_size: usize,
    lut_input_size: usize,
    output: *mut f32,
    output_stride: usize,
    frames: usize,
    outputs: usize,
    threshold: f32,
    seed: u64,
    random_connection: bool,
    binarize: bool,
) -> i32 {
    unsafe {
        bb5_lut_forward_f32(
            input,
            input_stride as u64,
            connection_indices,
            table,
            table_size as u64,
            lut_input_size as u64,
            output,
            output_stride as u64,
            frames as u64,
            outputs as u64,
            threshold,
            seed,
            random_connection as i32,
            binarize as i32,
        )
    }
}

pub fn forward_bit(
    input: *const u8,
    input_stride: usize,
    connection_indices: *const i32,
    table: *const f32,
    table_size: usize,
    lut_input_size: usize,
    output: *mut u8,
    output_stride: usize,
    frames: usize,
    outputs: usize,
    threshold: f32,
    binarize: bool,
) -> i32 {
    unsafe {
        bb5_lut_forward_bit(
            input,
            input_stride as u64,
            connection_indices,
            table,
            table_size as u64,
            lut_input_size as u64,
            output,
            output_stride as u64,
            frames as u64,
            outputs as u64,
            threshold,
            binarize as i32,
        )
    }
}

pub fn backward(
    input: *const f32,
    input_stride: usize,
    connection_indices: *const i32,
    input_nodes: usize,
    grad_output: *const f32,
    grad_stride: usize,
    grad_table: *mut f32,
    table_size: usize,
    lut_input_size: usize,
    grad_input: *mut f32,
    grad_input_stride: usize,
    frames: usize,
    outputs: usize,
    threshold: f32,
    seed: u64,
    random_connection: bool,
) -> i32 {
    unsafe {
        bb5_lut_backward_f32(
            input,
            input_stride as u64,
            connection_indices,
            input_nodes as u64,
            grad_output,
            grad_stride as u64,
            grad_table,
            table_size as u64,
            lut_input_size as u64,
            grad_input,
            grad_input_stride as u64,
            frames as u64,
            outputs as u64,
            threshold,
            seed,
            random_connection as i32,
        )
    }
}

pub fn backward_bit(
    input: *const u8,
    input_stride: usize,
    connection_indices: *const i32,
    input_nodes: usize,
    grad_output: *const f32,
    grad_stride: usize,
    grad_table: *mut f32,
    table_size: usize,
    lut_input_size: usize,
    grad_input: *mut f32,
    grad_input_stride: usize,
    frames: usize,
    outputs: usize,
) -> i32 {
    unsafe {
        bb5_lut_backward_bit(
            input,
            input_stride as u64,
            connection_indices,
            input_nodes as u64,
            grad_output,
            grad_stride as u64,
            grad_table,
            table_size as u64,
            lut_input_size as u64,
            grad_input,
            grad_input_stride as u64,
            frames as u64,
            outputs as u64,
        )
    }
}

pub fn adam_update(
    table: *mut f32,
    gradient: *mut f32,
    first_moment: *mut f32,
    second_moment: *mut f32,
    size: usize,
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    correction1: f32,
    correction2: f32,
    epsilon: f32,
) -> i32 {
    unsafe {
        bb5_adam_update_f32(
            table,
            gradient,
            first_moment,
            second_moment,
            size as u64,
            learning_rate,
            beta1,
            beta2,
            correction1,
            correction2,
            epsilon,
        )
    }
}
