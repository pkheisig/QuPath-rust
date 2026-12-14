// SPDX-License-Identifier: GPL-3.0-or-later
//! Compatibility with projects saved by the former Java/Rust TIFF reader.
//! QuPath loads a project entry's builder in preference to the embedded .qpdata builder.

use serde::Deserialize;
use serde_json::{Value, value::RawValue};
use std::fs;
use std::io::{self, Write};
use std::path::Path;

const RUST: &str = "qupath.lib.rust.RustTiffServerBuilder";
const BIO: &str = "qupath.lib.images.servers.bioformats.BioFormatsServerBuilder";

pub fn eligible(b: &Value) -> bool {
    if b["providerClassName"] != RUST
        || b["builderType"] != "uri"
        || b["metadata"]["isRGB"] != false
    {
        return false;
    }
    let Some(uri) = b["uri"].as_str() else {
        return false;
    };
    let path = uri.to_ascii_lowercase();
    if ![".tif", ".tiff", ".btf", ".qptiff"]
        .iter()
        .any(|e| path.ends_with(e))
    {
        return false;
    }
    // With no explicit series Rust selects zero, whereas Bio-Formats can choose the largest.
    match b["args"].as_array().map(Vec::as_slice) {
        Some([]) => true,
        Some([flag, n]) => {
            flag == "--series"
                && n.as_str().is_some_and(|s| {
                    s.bytes().all(|c| c.is_ascii_digit()) && s.parse::<i32>().is_ok()
                })
        }
        _ => false,
    }
}

fn convert_builder(b: &mut Value) {
    b["providerClassName"] = Value::from(BIO);
    if b["args"].as_array().is_some_and(Vec::is_empty) {
        b["args"] = serde_json::json!(["--series", "0"]);
    }
}

pub fn convert_embedded(json: &mut String) -> Result<(), String> {
    if !json.contains("RustTiffServerBuilder") {
        return Ok(());
    }
    let mut b: Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    if eligible(&b) {
        convert_builder(&mut b);
        *json = b.to_string();
    }
    Ok(())
}

// Borrow the exact JSON tokens so that dates, floating-point values, extensions, formatting
// and even unrelated strings containing the reader name survive byte for byte.
#[derive(Deserialize)]
struct Project<'a> {
    #[serde(borrow)]
    images: Vec<Entry<'a>>,
}

#[derive(Deserialize)]
struct Entry<'a> {
    #[serde(borrow, rename = "serverBuilder")]
    builder: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct Fields<'a> {
    #[serde(borrow, rename = "providerClassName")]
    provider: &'a RawValue,
    #[serde(borrow)]
    args: &'a RawValue,
}

fn converted_project(src: &str) -> io::Result<String> {
    let project: Project = serde_json::from_str(src)?;
    let mut edits = Vec::new();
    for raw in project.images.iter().filter_map(|e| e.builder) {
        let b: Value = serde_json::from_str(raw.get())?;
        if !eligible(&b) {
            continue;
        }
        let fields: Fields = serde_json::from_str(raw.get())?;
        edits.push((fields.provider.get(), format!("\"{BIO}\"")));
        if b["args"].as_array().is_some_and(Vec::is_empty) {
            edits.push((fields.args.get(), r#"["--series","0"]"#.into()));
        }
    }
    edits.sort_unstable_by_key(|(token, _)| token.as_ptr());
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0;
    for (token, replacement) in edits {
        let start = token.as_ptr() as usize - src.as_ptr() as usize;
        out.push_str(&src[cursor..start]);
        out.push_str(&replacement);
        cursor = start + token.len();
    }
    out.push_str(&src[cursor..]);
    Ok(out)
}

fn write_new(path: &Path, contents: &str, perms: &fs::Permissions) -> io::Result<()> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    // Never start with broader Unix permissions, even if a share rejects chmod.
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(perms.mode() & 0o777);
    }
    let mut f = options.open(path)?;
    // Restore any bits masked by umask where supported. SMB may allow creating
    // and replacing files without granting permission to change their mode.
    let _ = f.set_permissions(perms.clone());
    let result = (|| {
        f.write_all(contents.as_bytes())?;
        f.sync_all()
    })();
    if result.is_err() {
        drop(f);
        let _ = fs::remove_file(path);
    }
    result
}

/// Called only on explicit save. Refuse stale projects and never overwrite a previous backup.
pub fn migrate(path: &Path, expected_hash: &str) -> io::Result<()> {
    let info = fs::symlink_metadata(path)?;
    if !info.is_file() || info.permissions().readonly() {
        return Err(io::Error::other("Expected a writable regular project file"));
    }
    let original = fs::read_to_string(path)?;
    let changed = || io::Error::other("Project changed on disk. Reopen it before saving.");
    if crate::updater::sha256_bytes(original.as_bytes()) != expected_hash {
        return Err(changed());
    }
    let converted = converted_project(&original)?;
    if converted == original {
        return Ok(());
    }
    let backup = path.with_added_extension("pre-bioformats.bak");
    let perms = info.permissions();
    match write_new(&backup, &original, &perms) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            if !fs::symlink_metadata(&backup)?.is_file() || fs::read_to_string(&backup)? != original
            {
                return Err(io::Error::other(
                    "A different project backup already exists",
                ));
            }
        }
        result => result?,
    }
    let tmp = path.with_added_extension(format!("{}.tmp", crate::random_token_hex()));
    write_new(&tmp, &converted, &perms)?;
    let result = (|| {
        if fs::read_to_string(path)? != original {
            return Err(changed());
        }
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_known_non_rgb_tiff_builders_are_changed() {
        let base = json!({"providerClassName": RUST, "uri":"file:///Z:/A.ome.tif",
            "builderType":"uri","metadata":{"isRGB":false},"args":[]});
        let mut raw = base.to_string();
        convert_embedded(&mut raw).unwrap();
        let actual: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(actual["providerClassName"], BIO);
        assert_eq!(actual["args"], json!(["--series", "0"]));
        for (key, value) in [
            ("providerClassName", json!("other")),
            ("metadata", json!({})),
            ("metadata", json!({"isRGB":true})),
            ("args", json!(["--series", "-1"])),
            ("args", json!(["--name", "macro"])),
            ("builderType", json!("rotated")),
            ("uri", json!("file:///other.svs")),
        ] {
            let mut b = base.clone();
            b[key] = value;
            let mut s = b.to_string();
            convert_embedded(&mut s).unwrap();
            assert_eq!(s, b.to_string());
        }
        let src = json!({"images":[{"serverBuilder":base}]}).to_string();
        let updated: Value = serde_json::from_str(&converted_project(&src).unwrap()).unwrap();
        assert_eq!(updated["images"][0]["serverBuilder"], actual);
    }

    #[cfg(unix)]
    #[test]
    fn new_project_files_respect_private_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(crate::random_token_hex());
        write_new(&path, "project", &fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "project");
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn changed_project_or_existing_backup_is_not_overwritten() {
        let root = std::env::temp_dir().join(crate::random_token_hex());
        fs::create_dir(&root).unwrap();
        let path = root.join("p.qpproj");
        let backup = path.with_added_extension("pre-bioformats.bak");
        let src = json!({"images":[{"serverBuilder":{"providerClassName":RUST,
            "uri":"a.tif", "builderType":"uri","metadata":{"isRGB":false},"args":[]}}]})
        .to_string();
        let hash = crate::updater::sha256_bytes(src.as_bytes());
        fs::write(&path, "newer").unwrap();
        assert!(migrate(&path, &hash).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "newer");
        assert!(!backup.exists());
        fs::write(&path, &src).unwrap();
        fs::write(&backup, "older").unwrap();
        assert!(migrate(&path, &hash).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), src);
        assert_eq!(fs::read_to_string(&backup).unwrap(), "older");
        fs::remove_dir_all(root).unwrap();
    }
}
