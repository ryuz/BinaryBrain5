// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Input connection rules of sparse LUT layers.

use super::LayerError;
use super::random::Rng;
use std::collections::VecDeque;

/// How each output node selects its inputs (BinaryBrain4 `connection`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connection {
    /// Random inputs; every input is used once before any is reused, and an
    /// output node never takes the same input twice (BinaryBrain4 `ShuffleSet`).
    Random,
    /// Consecutive inputs: output `o`, input `i` -> `(o * n + i) % input_size`.
    Serial,
    /// Shapes `[C, H, W]` with the same `C`: output `(c, y, x)` takes random
    /// pixels of input channel `c` (one shuffled set per channel).
    Depthwise,
    /// Shapes `[C, H, W]` with the same `H`, `W`: output `(c, y, x)` takes
    /// random channels of input pixel `(y, x)` (one shuffled set per pixel).
    Pointwise,
}

impl Connection {
    pub fn parse(name: &str) -> Result<Self, LayerError> {
        match name {
            "" | "random" => Ok(Self::Random),
            "serial" => Ok(Self::Serial),
            "depthwise" => Ok(Self::Depthwise),
            "pointwise" => Ok(Self::Pointwise),
            other => Err(LayerError::InvalidParameter(format!(
                "unsupported connection rule {other:?} \
                 (use \"random\", \"serial\", \"depthwise\" or \"pointwise\")"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Serial => "serial",
            Self::Depthwise => "depthwise",
            Self::Pointwise => "pointwise",
        }
    }

    /// Builds the `[output_node][n]` input table.
    pub(crate) fn build(
        self,
        input_shape: &[usize],
        output_shape: &[usize],
        n: usize,
        seed: u64,
    ) -> Result<Vec<u32>, LayerError> {
        let input_size: usize = input_shape.iter().product();
        let output_size: usize = output_shape.iter().product();
        let mut table = vec![0u32; output_size * n];
        match self {
            Self::Serial => {
                for (index, value) in table.iter_mut().enumerate() {
                    *value = (index % input_size) as u32;
                }
            }
            Self::Random => {
                let mut set = ShuffleSet::new(input_size, seed);
                for node in table.chunks_mut(n) {
                    for (value, input) in node.iter_mut().zip(set.random_set(n)) {
                        *value = input as u32;
                    }
                }
            }
            Self::Depthwise => {
                let ([ic, ih, iw], [oc, oh, ow]) = shapes3(self, input_shape, output_shape)?;
                if ic != oc {
                    return Err(LayerError::InvalidParameter(format!(
                        "depthwise connection needs the same channels, got {ic} and {oc}"
                    )));
                }
                let mut rng = Rng::new(seed);
                for c in 0..oc {
                    let mut set = ShuffleSet::new(ih * iw, rng.next_u64());
                    for y in 0..oh {
                        for x in 0..ow {
                            let node = (c * oh + y) * ow + x;
                            for (i, p) in set.random_set(n).into_iter().enumerate() {
                                table[node * n + i] = ((c * ih + p / iw) * iw + p % iw) as u32;
                            }
                        }
                    }
                }
            }
            Self::Pointwise => {
                let ([ic, ih, iw], [oc, oh, ow]) = shapes3(self, input_shape, output_shape)?;
                if (ih, iw) != (oh, ow) {
                    return Err(LayerError::InvalidParameter(format!(
                        "pointwise connection needs the same height and width, got {ih}x{iw} and {oh}x{ow}"
                    )));
                }
                let mut rng = Rng::new(seed);
                for y in 0..oh {
                    for x in 0..ow {
                        let mut set = ShuffleSet::new(ic, rng.next_u64());
                        for c in 0..oc {
                            let node = (c * oh + y) * ow + x;
                            for (i, ch) in set.random_set(n).into_iter().enumerate() {
                                table[node * n + i] = ((ch * ih + y) * iw + x) as u32;
                            }
                        }
                    }
                }
            }
        }
        Ok(table)
    }
}

fn shapes3(
    connection: Connection,
    input_shape: &[usize],
    output_shape: &[usize],
) -> Result<([usize; 3], [usize; 3]), LayerError> {
    match (input_shape, output_shape) {
        ([a, b, c], [d, e, f]) => Ok(([*a, *b, *c], [*d, *e, *f])),
        _ => Err(LayerError::InvalidParameter(format!(
            "{} connection needs [C, H, W] input and output shapes, got {input_shape:?} and {output_shape:?}",
            connection.name()
        ))),
    }
}

/// Port of BinaryBrain4's `ShuffleSet` (with a different random generator).
struct ShuffleSet {
    rng: Rng,
    heap: VecDeque<usize>,
    reserve: Vec<usize>,
}

impl ShuffleSet {
    fn new(size: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut heap: Vec<usize> = (0..size).collect();
        rng.shuffle(&mut heap);
        Self {
            rng,
            heap: heap.into(),
            reserve: Vec::new(),
        }
    }

    fn random_set(&mut self, n: usize) -> Vec<usize> {
        let mut set = Vec::with_capacity(n);
        let mut stash = Vec::with_capacity(n);
        for _ in 0..n {
            if self.heap.is_empty() {
                let mut heap = std::mem::take(&mut self.reserve);
                self.rng.shuffle(&mut heap);
                self.heap = heap.into();
            }
            if self.heap.is_empty() {
                let mut heap = std::mem::take(&mut stash);
                self.rng.shuffle(&mut heap);
                self.heap = heap.into();
            }
            let item = self.heap.pop_front().expect("ShuffleSet has items");
            set.push(item);
            stash.push(item);
        }
        self.reserve.extend(stash);
        set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_connection_wraps_around() {
        let table = Connection::Serial.build(&[4], &[3], 2, 1).unwrap();
        assert_eq!(table, vec![0, 1, 2, 3, 0, 1]);
    }

    #[test]
    fn random_connection_uses_every_input_before_reuse() {
        let table = Connection::Random.build(&[12], &[2], 6, 7).unwrap();
        let mut sorted: Vec<u32> = table.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..12).collect::<Vec<u32>>());
        // No duplicated input within one output node.
        for node in table.chunks(6) {
            let mut inputs = node.to_vec();
            inputs.sort_unstable();
            inputs.dedup();
            assert_eq!(inputs.len(), 6);
        }
    }

    #[test]
    fn depthwise_connection_stays_in_the_channel() {
        let table = Connection::Depthwise
            .build(&[3, 3, 3], &[3, 1, 1], 6, 5)
            .unwrap();
        for (c, node) in table.chunks(6).enumerate() {
            let mut inputs = node.to_vec();
            assert!(inputs.iter().all(|&i| i as usize / 9 == c));
            inputs.sort_unstable();
            inputs.dedup();
            assert_eq!(inputs.len(), 6);
        }
    }

    #[test]
    fn pointwise_connection_stays_at_the_pixel() {
        let table = Connection::Pointwise
            .build(&[8, 2, 3], &[4, 2, 3], 6, 5)
            .unwrap();
        for (node, inputs) in table.chunks(6).enumerate() {
            let pixel = node % 6;
            assert!(inputs.iter().all(|&i| i as usize % 6 == pixel));
        }
    }
}
