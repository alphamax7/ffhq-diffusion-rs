//! File I/O for checkpoints: read, and write atomically.
//!
//! A checkpoint is written to `<path>.tmp` and then renamed over `<path>`. `rename` on
//! one filesystem is atomic, so a reader sees either the old file or the new one — never
//! a half-written mixture. If the write or the rename fails, the temporary file is
//! removed and the previous checkpoint is left exactly as it was.
//!
//! A `<path>.tmp` left behind by a killed process is harmless: readers never look at it
//! and the next [`write_atomic`] overwrites it.

use std::fs;
use std::io::Write;

use crate::core::{Error, Result};

/// The temporary path a save writes to before renaming over `path`.
pub fn tmp_path(path: &str) -> String {
    format!("{path}.tmp")
}

/// Read a whole file.
pub fn read_bytes(path: &str) -> Result<Vec<u8>> {
    fs::read(path).map_err(|e| Error::Io(format!("read {path}: {e}")))
}

/// Write `bytes` to `path` atomically: temporary file, flush, rename, directory sync.
///
/// The temporary file is removed if anything fails before the rename, so a failed save
/// leaves no partial file and never touches the checkpoint already at `path`.
pub fn write_atomic(path: &str, bytes: &[u8]) -> Result<()> {
    let tmp = tmp_path(path);
    let mut file = fs::File::create(&tmp).map_err(|e| Error::Io(format!("create {tmp}: {e}")))?;
    let written = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(Error::Io(format!("write {tmp}: {e}")));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(Error::Io(format!("rename {tmp} -> {path}: {e}")));
    }
    // Durability of the rename itself: sync the directory when the platform lets us.
    // This is best-effort — a filesystem that refuses a directory fsync does not make
    // the checkpoint wrong, it only weakens the crash guarantee.
    if let Some(dir) = parent_dir(path) {
        if let Ok(handle) = fs::File::open(&dir) {
            let _ = handle.sync_all();
        }
    }
    Ok(())
}

/// The directory part of `path`, or `None` when `path` has none.
fn parent_dir(path: &str) -> Option<String> {
    match path.rfind(['/', '\\']) {
        Some(0) => Some(path[..1].to_string()),
        Some(i) => Some(path[..i].to_string()),
        None => None,
    }
}
