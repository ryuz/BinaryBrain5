// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Dataset readers used by the native and Python examples.

use crate::tensor::{DType, FrameBuffer, TensorError};
use flate2::read::GzDecoder;
use std::fmt;
use std::io::Read;
use std::path::Path;

#[derive(Debug)]
pub enum DataError {
    Io(std::io::Error),
    InvalidFormat(&'static str),
    OutOfRange { index: usize, length: usize },
    Tensor(TensorError),
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::InvalidFormat(message) => write!(f, "{message}"),
            Self::OutOfRange { index, length } => {
                write!(
                    f,
                    "dataset index {index} is out of range for length {length}"
                )
            }
            Self::Tensor(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for DataError {}

impl From<std::io::Error> for DataError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<TensorError> for DataError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

/// MNIST images and labels in the uncompressed IDX format.
///
/// Images are normalized to `f32` in the range `[0, 1]`. Gzip handling remains
/// in the Python example so this core reader stays dependency-free.
pub struct MnistDataset {
    images: Vec<f32>,
    labels: Vec<u8>,
    rows: usize,
    columns: usize,
}

impl MnistDataset {
    pub fn from_idx(
        images_path: impl AsRef<Path>,
        labels_path: impl AsRef<Path>,
    ) -> Result<Self, DataError> {
        let images = std::fs::read(images_path)?;
        let labels = std::fs::read(labels_path)?;
        Self::from_bytes(&images, &labels)
    }

    pub fn from_gzip_idx(
        images_path: impl AsRef<Path>,
        labels_path: impl AsRef<Path>,
    ) -> Result<Self, DataError> {
        let images = read_gzip(images_path)?;
        let labels = read_gzip(labels_path)?;
        Self::from_bytes(&images, &labels)
    }

    pub fn from_bytes(images: &[u8], labels: &[u8]) -> Result<Self, DataError> {
        let (image_count, rows, columns, image_payload) = parse_images(images)?;
        let label_count = parse_labels(labels)?;
        if image_count != label_count {
            return Err(DataError::InvalidFormat(
                "MNIST image and label counts do not match",
            ));
        }
        let expected_pixels = image_count
            .checked_mul(rows)
            .and_then(|value| value.checked_mul(columns))
            .ok_or(DataError::InvalidFormat("MNIST image dimensions overflow"))?;
        if image_payload.len() != expected_pixels {
            return Err(DataError::InvalidFormat(
                "MNIST image payload length does not match its header",
            ));
        }
        let images = image_payload
            .iter()
            .map(|value| f32::from(*value) / 255.0)
            .collect();
        Ok(Self {
            images,
            labels: labels[8..].to_vec(),
            rows,
            columns,
        })
    }

    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn image(&self, index: usize) -> Result<&[f32], DataError> {
        self.check_index(index)?;
        let pixels = self.rows * self.columns;
        Ok(&self.images[index * pixels..(index + 1) * pixels])
    }

    pub fn label(&self, index: usize) -> Result<u8, DataError> {
        self.check_index(index)?;
        Ok(self.labels[index])
    }

    pub fn batch(&self, indices: &[usize]) -> Result<(FrameBuffer, Vec<u8>), DataError> {
        let pixels = self.rows * self.columns;
        let mut values: Vec<f32> = Vec::with_capacity(indices.len() * pixels);
        let mut labels = Vec::with_capacity(indices.len());
        for &index in indices {
            values.extend(self.image(index)?);
            labels.push(self.label(index)?);
        }
        let frame_buffer = FrameBuffer::from_values(
            indices.len(),
            vec![pixels],
            DType::F32,
            values.into_iter().map(f64::from).collect(),
            true,
        )?;
        Ok((frame_buffer, labels))
    }

    fn check_index(&self, index: usize) -> Result<(), DataError> {
        if index >= self.len() {
            return Err(DataError::OutOfRange {
                index,
                length: self.len(),
            });
        }
        Ok(())
    }
}

fn parse_images(bytes: &[u8]) -> Result<(usize, usize, usize, &[u8]), DataError> {
    if bytes.len() < 16 || read_u32(bytes, 0)? != 2051 {
        return Err(DataError::InvalidFormat("invalid MNIST image IDX header"));
    }
    let count = read_u32(bytes, 4)? as usize;
    let rows = read_u32(bytes, 8)? as usize;
    let columns = read_u32(bytes, 12)? as usize;
    Ok((count, rows, columns, &bytes[16..]))
}

fn parse_labels(bytes: &[u8]) -> Result<usize, DataError> {
    if bytes.len() < 8 || read_u32(bytes, 0)? != 2049 {
        return Err(DataError::InvalidFormat("invalid MNIST label IDX header"));
    }
    let count = read_u32(bytes, 4)? as usize;
    if bytes.len() - 8 != count {
        return Err(DataError::InvalidFormat(
            "MNIST label payload length does not match its header",
        ));
    }
    Ok(count)
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, DataError> {
    let end = offset
        .checked_add(4)
        .ok_or(DataError::InvalidFormat("IDX offset overflow"))?;
    let value = bytes
        .get(offset..end)
        .ok_or(DataError::InvalidFormat("truncated IDX header"))?;
    Ok(u32::from_be_bytes([value[0], value[1], value[2], value[3]]))
}

fn read_gzip(path: impl AsRef<Path>) -> Result<Vec<u8>, DataError> {
    let file = std::fs::File::open(path)?;
    let mut decoder = GzDecoder::new(file);
    let mut bytes = Vec::new();
    decoder.read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Vec<u8>, Vec<u8>) {
        let mut images = Vec::from(2051_u32.to_be_bytes());
        images.extend_from_slice(&2_u32.to_be_bytes());
        images.extend_from_slice(&1_u32.to_be_bytes());
        images.extend_from_slice(&2_u32.to_be_bytes());
        images.extend_from_slice(&[0, 255, 64, 128]);
        let mut labels = Vec::from(2049_u32.to_be_bytes());
        labels.extend_from_slice(&2_u32.to_be_bytes());
        labels.extend_from_slice(&[3, 7]);
        (images, labels)
    }

    #[test]
    fn parses_idx_and_creates_frame_batches() {
        let (images, labels) = fixture();
        let dataset = MnistDataset::from_bytes(&images, &labels).unwrap();
        assert_eq!(dataset.len(), 2);
        assert_eq!(dataset.rows(), 1);
        assert_eq!(dataset.columns(), 2);
        assert_eq!(dataset.label(1).unwrap(), 7);
        assert_eq!(dataset.image(0).unwrap(), &[0.0, 1.0]);

        let (batch, batch_labels) = dataset.batch(&[1, 0]).unwrap();
        assert_eq!(batch.frame_size(), 2);
        assert_eq!(batch.node_shape(), &[2]);
        assert_eq!(batch_labels, vec![7, 3]);
        for (actual, expected) in
            batch
                .to_vec()
                .unwrap()
                .into_iter()
                .zip([64.0 / 255.0, 128.0 / 255.0, 0.0, 1.0])
        {
            assert!((actual - expected).abs() < 1.0e-6);
        }
    }

    #[test]
    fn rejects_invalid_idx_headers_and_indices() {
        let (mut images, labels) = fixture();
        images[3] = 0;
        assert!(MnistDataset::from_bytes(&images, &labels).is_err());
        let (images, labels) = fixture();
        let dataset = MnistDataset::from_bytes(&images, &labels).unwrap();
        assert!(dataset.image(2).is_err());
    }
}
