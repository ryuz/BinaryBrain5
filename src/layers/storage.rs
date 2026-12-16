// --------------------------------------------------------------------------
//  Binary Brain  -- binary neural net framework
//
//                                Copyright (C) 2018-2026 by Ryuji Fuchikami
//                                https://github.com/ryuz
//                                ryufuchi@gmail.com
// --------------------------------------------------------------------------

//! Saving and loading networks (BinaryBrain4 `binarybrain.storage`).
//!
//! A network is saved as `<path>/<date>/<name>.bb_net` in BinaryBrain4's
//! object format, so files can be exchanged with BinaryBrain4 for the
//! supported layers. `<date>` is `YYYYMMDD_hhmmss` (local time) and old
//! dated directories beyond the backup count are removed, as BinaryBrain4.

use super::object::{ObjectReader, ObjectWriter};
use super::{Layer, LayerError};
use std::path::{Path, PathBuf};

fn io_error(path: &Path, error: std::io::Error) -> LayerError {
    LayerError::InvalidParameter(format!("{}: {error}", path.display()))
}

/// Serializes a layer (BinaryBrain4 `Model.dumps`).
pub fn dump_layer(layer: &dyn Layer) -> Result<Vec<u8>, LayerError> {
    let mut writer = ObjectWriter::new();
    layer.dump_object(&mut writer)?;
    Ok(writer.into_bytes())
}

/// Loads serialized data into a layer of the same structure and returns
/// the number of bytes used (BinaryBrain4 `Model.loads`).
pub fn load_layer(layer: &mut dyn Layer, data: &[u8]) -> Result<usize, LayerError> {
    let mut reader = ObjectReader::new(data);
    layer.load_object(&mut reader)?;
    Ok(reader.position())
}

/// Writes `<path>/<name>.bb_net` (BinaryBrain4 `save_models`); `name`
/// defaults to the layer name (`Sequential` for a network).
pub fn save_models(path: &Path, net: &dyn Layer, name: Option<&str>) -> Result<(), LayerError> {
    std::fs::create_dir_all(path).map_err(|e| io_error(path, e))?;
    let file = path.join(format!("{}.bb_net", name.unwrap_or(net.name())));
    std::fs::write(&file, dump_layer(net)?).map_err(|e| io_error(&file, e))
}

/// Reads `<path>/<name>.bb_net` into `net` (BinaryBrain4 `load_models`).
/// Returns `false` when the file does not exist.
pub fn load_models(
    path: &Path,
    net: &mut dyn Layer,
    name: Option<&str>,
) -> Result<bool, LayerError> {
    let file = path.join(format!("{}.bb_net", name.unwrap_or(net.name())));
    if !file.exists() {
        return Ok(false);
    }
    let data = std::fs::read(&file).map_err(|e| io_error(&file, e))?;
    load_layer(net, &data)?;
    Ok(true)
}

/// Saves `net` under `<path>/<name>` (`name` defaults to the current date)
/// and keeps the `backups` newest dated directories (negative: keep all).
/// Returns the name used (BinaryBrain4 `save_networks`).
pub fn save_networks(
    path: &Path,
    net: &dyn Layer,
    name: Option<&str>,
    backups: i64,
) -> Result<String, LayerError> {
    save_networks_as(path, net, name, backups, None)
}

/// [`save_networks`] writing `<file_name>.bb_net`: BinaryBrain4 names the
/// file after the network's instance name (`set_name`), falling back to the
/// layer name.
pub fn save_networks_as(
    path: &Path,
    net: &dyn Layer,
    name: Option<&str>,
    backups: i64,
    file_name: Option<&str>,
) -> Result<String, LayerError> {
    std::fs::create_dir_all(path).map_err(|e| io_error(path, e))?;
    let name = name.map(str::to_string).unwrap_or_else(get_date_string);
    save_models(&path.join(&name), net, file_name)?;
    if backups >= 0 {
        remove_backups(path, backups as usize)?;
    }
    Ok(name)
}

/// Loads `net` from `<path>/<name>`, or from the newest dated directory
/// when `name` is `None` (BinaryBrain4 `load_networks`). Returns `false`
/// when nothing was found.
pub fn load_networks(
    path: &Path,
    net: &mut dyn Layer,
    name: Option<&str>,
) -> Result<bool, LayerError> {
    load_networks_as(path, net, name, None)
}

/// [`load_networks`] reading `<file_name>.bb_net` (see
/// [`save_networks_as`]); when that file does not exist, the layer-name file
/// written by earlier BinaryBrain5 versions is read.
pub fn load_networks_as(
    path: &Path,
    net: &mut dyn Layer,
    name: Option<&str>,
    file_name: Option<&str>,
) -> Result<bool, LayerError> {
    let data_path = match name {
        Some(name) => path.join(name),
        None => match get_latest_path(path) {
            Some(latest) => latest,
            None => return Ok(false),
        },
    };
    if file_name.is_some() && load_models(&data_path, net, file_name)? {
        return Ok(true);
    }
    load_models(&data_path, net, None)
}

/// `YYYYMMDD_hhmmss` of the local time (BinaryBrain4 `get_date_string`).
pub fn get_date_string() -> String {
    let tm = local_time();
    format!(
        "{:04}{:02}{:02}_{:02}{:02}{:02}",
        tm.0, tm.1, tm.2, tm.3, tm.4, tm.5
    )
}

fn is_date_string(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 15
        && bytes[8] == b'_'
        && bytes
            .iter()
            .enumerate()
            .all(|(i, b)| i == 8 || b.is_ascii_digit())
}

fn dated_directories(path: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(path) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| is_date_string(name))
        .collect();
    names.sort_unstable_by(|a, b| b.cmp(a));
    names
}

/// The newest dated directory under `path` (BinaryBrain4
/// `get_latest_path`).
pub fn get_latest_path(path: &Path) -> Option<PathBuf> {
    dated_directories(path)
        .into_iter()
        .next()
        .map(|name| path.join(name))
}

/// Removes dated directories except the `keeps` newest; a directory that
/// contains `__no_delete__` is kept and not counted.
fn remove_backups(path: &Path, keeps: usize) -> Result<(), LayerError> {
    let targets: Vec<String> = dated_directories(path)
        .into_iter()
        .filter(|name| !path.join(name).join("__no_delete__").exists())
        .collect();
    for name in targets.iter().skip(keeps) {
        let dir = path.join(name);
        std::fs::remove_dir_all(&dir).map_err(|e| io_error(&dir, e))?;
    }
    Ok(())
}

/// `(year, month, day, hour, minute, second)` of the local time.
fn local_time() -> (i32, i32, i32, i32, i32, i32) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Tm {
            sec: i32,
            min: i32,
            hour: i32,
            mday: i32,
            mon: i32,
            year: i32,
            wday: i32,
            yday: i32,
            isdst: i32,
            gmtoff: std::ffi::c_long,
            zone: *const std::ffi::c_char,
        }
        unsafe extern "C" {
            fn localtime_r(time: *const i64, result: *mut Tm) -> *mut Tm;
        }
        let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
        // SAFETY: localtime_r fills `tm` and does not keep the pointers.
        if !unsafe { localtime_r(&now, tm.as_mut_ptr()) }.is_null() {
            let tm = unsafe { tm.assume_init() };
            return (tm.year + 1900, tm.mon + 1, tm.mday, tm.hour, tm.min, tm.sec);
        }
    }
    // UTC fallback (civil date from days since the epoch).
    let days = now.div_euclid(86_400);
    let secs = now.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (
        year as i32,
        month as i32,
        day as i32,
        (secs / 3600) as i32,
        (secs / 60 % 60) as i32,
        (secs % 60) as i32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_strings_are_recognized() {
        let date = get_date_string();
        assert!(is_date_string(&date), "{date}");
        assert!(!is_date_string("20261215-120000"));
        assert!(!is_date_string("latest"));
    }
}
