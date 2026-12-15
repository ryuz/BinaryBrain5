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
}

impl Connection {
    pub fn parse(name: &str) -> Result<Self, LayerError> {
        match name {
            "" | "random" => Ok(Self::Random),
            "serial" => Ok(Self::Serial),
            other => Err(LayerError::InvalidParameter(format!(
                "unsupported connection rule {other:?} (use \"random\" or \"serial\")"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Serial => "serial",
        }
    }

    /// Builds the `[output_node][n]` input table.
    pub(crate) fn build(
        self,
        input_size: usize,
        output_size: usize,
        n: usize,
        seed: u64,
    ) -> Vec<u32> {
        let mut table = Vec::with_capacity(output_size * n);
        match self {
            Self::Serial => {
                for index in 0..output_size * n {
                    table.push((index % input_size) as u32);
                }
            }
            Self::Random => {
                let mut set = ShuffleSet::new(input_size, seed);
                for _ in 0..output_size {
                    table.extend(set.random_set(n).into_iter().map(|value| value as u32));
                }
            }
        }
        table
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
        let table = Connection::Serial.build(4, 3, 2, 1);
        assert_eq!(table, vec![0, 1, 2, 3, 0, 1]);
    }

    #[test]
    fn random_connection_uses_every_input_before_reuse() {
        let table = Connection::Random.build(12, 2, 6, 7);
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
}
