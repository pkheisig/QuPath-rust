// SPDX-License-Identifier: GPL-3.0-or-later
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

/// Write beside the destination so replacement is on one volume. In particular,
/// do not delete the previous file if an SMB lock prevents replacement.
pub fn replace(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".qupath-{}.tmp", crate::random_token_hex()));
    let mut options = fs::OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(fs::metadata(path).map_or(0o600, |m| m.permissions().mode() & 0o777));
    }
    let mut f = options.open(&tmp)?;
    let result = f.write_all(bytes).and_then(|_| f.sync_all());
    drop(f);
    result
        .and_then(|_| fs::rename(&tmp, path))
        .inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })
}

#[test]
fn failed_replacement_preserves_target_and_cleans_up() {
    let dir = std::env::temp_dir().join(crate::random_token_hex());
    let path = dir.join("existing");
    fs::create_dir_all(&path).unwrap();
    fs::write(path.join("marker"), b"keep").unwrap();
    assert!(replace(&path, b"new").is_err());
    assert_eq!(fs::read(path.join("marker")).unwrap(), b"keep");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(dir).unwrap();
}
