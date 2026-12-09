// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! QuPath object classifier parser & parallel evaluator (zero JVM, zero OpenCV).
//!
//! Supports all standard QuPath `classifiers/object_classifiers/*.json` types:
//! - OpenCV `RTrees` / `DTrees` (`OpenCVMLClassifier`) compiled into flat arrays and evaluated
//!   directly over mmap'd `.qprust` measurements via `qupath_rust_core::classify::eval_rtrees_flat`.
//! - `SimpleClassifier` (single-measurement threshold classifier).
//! - `CompositeClassifier` (nested sequential sub-classifiers with QuPath `PathClass` merging).
//! - Automatic QuPath v0.5 <-> v0.6 intensity measurement name compatibility fallback.

use qupath_rust_core::classify::PreparedForest;
use qupath_rust_core::qpdata::{
    QpRustStore, KIND_ANNOTATION, KIND_CELL, KIND_DETECTION, KIND_TILE,
};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use crate::project::parse_qupath_color_json;

#[derive(Clone, Debug)]
pub struct ClassSpec {
    pub name: String,
    pub color: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectFilter {
    DetectionsAll,
    Cells,
    Tiles,
    DetectionsOnly,
    Annotations,
    All,
}

impl ObjectFilter {
    fn from_json(val: Option<&Value>) -> Self {
        let Some(s) = val.and_then(|v| v.as_str()) else {
            return Self::DetectionsAll;
        };
        match s {
            "CELLS" => Self::Cells,
            "TILES" => Self::Tiles,
            "DETECTIONS" => Self::DetectionsOnly,
            "ANNOTATIONS" => Self::Annotations,
            "ALL" => Self::All,
            _ => Self::DetectionsAll,
        }
    }

    pub fn matches_kind(self, kind: u8) -> bool {
        match self {
            Self::DetectionsAll => matches!(kind, KIND_DETECTION | KIND_CELL | KIND_TILE),
            Self::Cells => kind == KIND_CELL,
            Self::Tiles => kind == KIND_TILE,
            Self::DetectionsOnly => kind == KIND_DETECTION,
            Self::Annotations => kind == KIND_ANNOTATION,
            Self::All => matches!(
                kind,
                KIND_ANNOTATION | KIND_DETECTION | KIND_CELL | KIND_TILE
            ),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompiledForest {
    pub tree_roots: Vec<i32>,
    pub node_feat: Vec<i32>,
    pub node_thresh: Vec<f32>,
    pub node_left: Vec<i32>,
    pub node_right: Vec<i32>,
    pub node_missing_child: Vec<i32>,
    pub node_class_idx: Vec<i32>,
    pub node_missing_subst: Option<Vec<f32>>,
    pub class_labels: Vec<i32>,
}

#[derive(Clone, Debug)]
pub enum ParsedClassifier {
    RTrees {
        filter: ObjectFilter,
        measurements: Vec<String>,
        path_classes: Vec<Option<ClassSpec>>,
        forest: CompiledForest,
    },
    Threshold {
        filter: ObjectFilter,
        measurement: String,
        threshold: f64,
        below: Option<ClassSpec>,
        equals: Option<ClassSpec>,
        above: Option<ClassSpec>,
    },
    Composite(Vec<ParsedClassifier>),
}

/// Convert between QuPath v0.5 (`<Channel>: <Compartment>: <Stat>`) and
/// QuPath v0.6+ (`<Compartment>: <Channel>: <Stat>`) intensity measurement names.
pub fn swap_legacy_intensity_name(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("Smoothed: ") {
        let sep = rest.find(": ")?;
        let prefix = &name[.."Smoothed: ".len() + sep + 2];
        let swapped = swap_core(&rest[sep + 2..])?;
        return Some(format!("{prefix}{swapped}"));
    }
    swap_core(name)
}

fn is_compartment(s: &str) -> bool {
    matches!(s, "Nucleus" | "Cytoplasm" | "Membrane" | "Cell")
}

fn swap_core(name: &str) -> Option<String> {
    let first_sep = name.find(": ")?;
    let last_sep = name.rfind(": ")?;
    if last_sep <= first_sep {
        return None;
    }
    let stat = &name[last_sep + 2..];
    if stat.is_empty() || is_compartment(stat) {
        return None;
    }
    let prev_sep = name[..last_sep].rfind(": ")?;
    let first_part = &name[..first_sep];
    let prev_part = &name[prev_sep + 2..last_sep];
    let first_is_comp = is_compartment(first_part);
    let prev_is_comp = is_compartment(prev_part);
    if first_is_comp == prev_is_comp {
        return None;
    }
    if first_is_comp {
        let channel = &name[first_sep + 2..last_sep];
        if channel.is_empty() {
            return None;
        }
        Some(format!("{channel}: {first_part}: {stat}"))
    } else {
        let channel = &name[..prev_sep];
        if channel.is_empty() {
            return None;
        }
        Some(format!("{prev_part}: {channel}: {stat}"))
    }
}

fn parse_path_class(val: Option<&Value>) -> Option<ClassSpec> {
    let v = val?;
    if v.is_null() {
        return None;
    }
    if let Some(s) = v.as_str() {
        if s.is_empty() || s.eq_ignore_ascii_case("Ignore*") || s.ends_with('*') {
            return None;
        }
        return Some(ClassSpec {
            name: s.to_string(),
            color: -1,
        });
    }
    let name = v.get("name").and_then(|n| n.as_str())?;
    if name.is_empty() || name.ends_with('*') {
        return None;
    }
    // Derived PathClass can carry `parentClass`
    let full_name = if let Some(parent) = parse_path_class(v.get("parentClass")) {
        format!("{}: {}", parent.name, name)
    } else {
        name.to_string()
    };
    let color = parse_qupath_color_json(v.get("color"));
    Some(ClassSpec {
        name: full_name,
        color,
    })
}

fn read_i32_array(val: Option<&Value>) -> Option<Vec<i32>> {
    let arr = val?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_i64().or_else(|| item.as_f64().map(|f| f as i64))? as i32);
    }
    Some(out)
}

fn read_f32_array(val: Option<&Value>) -> Option<Vec<f32>> {
    let arr = val?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_f64()? as f32);
    }
    Some(out)
}

/// Compile an OpenCV 4.x FileStorage JSON `opencv_ml_rtrees` / `opencv_ml_dtrees` object
/// (or a direct flat-array forest object) into `CompiledForest`.
fn parse_statmodel_forest(model_body: &Value) -> Result<CompiledForest, String> {
    // 1. Direct flat-array format (used by compiled/synthetic classifiers)
    if let Some(roots) = read_i32_array(model_body.get("tree_roots")) {
        let node_feat = read_i32_array(model_body.get("node_feat"))
            .ok_or("missing node_feat in flat RTrees")?;
        let node_thresh = read_f32_array(model_body.get("node_thresh"))
            .ok_or("missing node_thresh in flat RTrees")?;
        let node_left = read_i32_array(model_body.get("node_left"))
            .ok_or("missing node_left in flat RTrees")?;
        let node_right = read_i32_array(model_body.get("node_right"))
            .ok_or("missing node_right in flat RTrees")?;
        let n_nodes = node_feat.len();
        let node_missing_child = read_i32_array(model_body.get("node_missing_child"))
            .unwrap_or_else(|| node_left.clone());
        let node_class_idx = read_i32_array(model_body.get("node_class_idx"))
            .unwrap_or_else(|| vec![0; n_nodes]);
        let node_missing_subst = read_f32_array(model_body.get("node_missing_subst"));
        let class_labels = read_i32_array(model_body.get("class_labels"))
            .ok_or("missing class_labels in flat RTrees")?;
        return Ok(CompiledForest {
            tree_roots: roots,
            node_feat,
            node_thresh,
            node_left,
            node_right,
            node_missing_child,
            node_class_idx,
            node_missing_subst,
            class_labels,
        });
    }

    // 2. Standard OpenCV 4.x FileStorage JSON (`opencv_ml_rtrees` / `opencv_ml_dtrees`)
    let class_labels = read_i32_array(model_body.get("class_labels"))
        .filter(|v| !v.is_empty())
        .ok_or("missing class_labels in OpenCV statmodel")?;
    let var_idx = read_i32_array(model_body.get("var_idx"));
    let missing_subst = read_f32_array(model_body.get("missing_subst"));

    let trees = model_body
        .get("trees")
        .and_then(|v| v.as_array())
        .ok_or("missing `trees` array in OpenCV RTrees/DTrees model")?;

    let mut tree_roots = Vec::with_capacity(trees.len());
    let mut node_feat = Vec::new();
    let mut node_thresh = Vec::new();
    let mut node_left = Vec::new();
    let mut node_right = Vec::new();
    let mut node_missing_child = Vec::new();
    let mut node_class_idx = Vec::new();
    let mut node_missing_subst = missing_subst.as_ref().map(|_| Vec::new());

    for tree in trees {
        let nodes = tree
            .get("nodes")
            .and_then(|v| v.as_array())
            .ok_or("missing `nodes` in OpenCV tree")?;
        if nodes.is_empty() {
            continue;
        }
        let base_idx = node_feat.len();
        tree_roots.push(base_idx as i32);

        // Pre-allocate all nodes for this tree; resolve children via pre-order depth stack
        let n = nodes.len();
        let mut depths = Vec::with_capacity(n);
        let mut is_internal = Vec::with_capacity(n);
        let mut inversed_flags = Vec::with_capacity(n);
        let mut default_dirs = Vec::with_capacity(n);

        for nd in nodes {
            let depth = nd.get("depth").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            depths.push(depth);
            let splits = nd.get("splits").and_then(|v| v.as_array());
            let first_split = splits.and_then(|arr| arr.first());
            if let Some(sp) = first_split {
                let raw_var = sp.get("var").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                let feat = if let Some(ref vi) = var_idx {
                    if raw_var >= 0 && (raw_var as usize) < vi.len() {
                        vi[raw_var as usize]
                    } else {
                        raw_var
                    }
                } else {
                    raw_var
                };
                let thresh = sp
                    .get("le")
                    .or_else(|| sp.get("c"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32;
                let inv = sp
                    .get("inversed")
                    .map(|v| v.as_bool().unwrap_or_else(|| v.as_i64().unwrap_or(0) != 0))
                    .unwrap_or(false);
                let def_dir = nd
                    .get("default_dir")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(-1) as i32;
                node_feat.push(feat);
                node_thresh.push(thresh);
                node_left.push(-1);
                node_right.push(-1);
                node_missing_child.push(-1);
                node_class_idx.push(0);
                if let Some(ref mut nms) = node_missing_subst {
                    let sub_val = missing_subst
                        .as_ref()
                        .and_then(|ms| ms.get(feat as usize).copied())
                        .unwrap_or(0.0);
                    nms.push(sub_val);
                }
                is_internal.push(true);
                inversed_flags.push(inv);
                default_dirs.push(def_dir);
            } else {
                // Leaf node
                let cidx = if let Some(nci) = nd.get("norm_class_idx").and_then(|v| v.as_i64()) {
                    nci as i32
                } else {
                    let lbl = nd.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0).round() as i32;
                    class_labels
                        .iter()
                        .position(|&c| c == lbl)
                        .unwrap_or(0) as i32
                };
                node_feat.push(-1);
                node_thresh.push(0.0);
                node_left.push(-1);
                node_right.push(-1);
                node_missing_child.push(-1);
                node_class_idx.push(cidx.clamp(0, (class_labels.len() as i32) - 1));
                if let Some(ref mut nms) = node_missing_subst {
                    nms.push(0.0);
                }
                is_internal.push(false);
                inversed_flags.push(false);
                default_dirs.push(-1);
            }
        }

        // Wire left/right child indices from OpenCV pre-order depth traversal
        // Stack entries: (local_node_idx, depth, assigned_left_yet)
        let mut stack: Vec<(usize, i32, bool)> = Vec::with_capacity(64);
        for local_i in 0..n {
            let d = depths[local_i];
            let global_i = (base_idx + local_i) as i32;
            while let Some(&(_, parent_d, _)) = stack.last() {
                if d <= parent_d {
                    stack.pop();
                } else {
                    break;
                }
            }
            if let Some(top) = stack.last_mut() {
                let p_local = top.0;
                let p_global = base_idx + p_local;
                if !top.2 {
                    node_left[p_global] = global_i;
                    top.2 = true;
                } else {
                    node_right[p_global] = global_i;
                    stack.pop();
                }
            }
            if is_internal[local_i] {
                stack.push((local_i, d, false));
            }
        }

        // Apply inversed flag and default_dir missing child routing
        for local_i in 0..n {
            if !is_internal[local_i] {
                continue;
            }
            let g = base_idx + local_i;
            if inversed_flags[local_i] {
                let tmp = node_left[g];
                node_left[g] = node_right[g];
                node_right[g] = tmp;
            }
            if node_left[g] < 0 {
                node_left[g] = g as i32;
            }
            if node_right[g] < 0 {
                node_right[g] = node_left[g];
            }
            node_missing_child[g] = if default_dirs[local_i] < 0 {
                node_left[g]
            } else {
                node_right[g]
            };
        }
    }

    if tree_roots.is_empty() {
        return Err("OpenCV RTrees/DTrees model contained zero trees".into());
    }

    Ok(CompiledForest {
        tree_roots,
        node_feat,
        node_thresh,
        node_left,
        node_right,
        node_missing_child,
        node_class_idx,
        node_missing_subst,
        class_labels,
    })
}

pub fn parse_classifier_json(val: &Value) -> Result<ParsedClassifier, String> {
    let ty = val
        .get("object_classifier_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    // 1. CompositeClassifier
    if ty.contains("Composite") || val.get("classifiers").is_some() {
        let arr = val
            .get("classifiers")
            .and_then(|v| v.as_array())
            .ok_or("CompositeClassifier missing `classifiers` array")?;
        let mut children = Vec::with_capacity(arr.len());
        for c in arr {
            children.push(parse_classifier_json(c)?);
        }
        return Ok(ParsedClassifier::Composite(children));
    }

    let filter = ObjectFilter::from_json(val.get("filter"));

    // 2. SimpleClassifier (Threshold)
    if ty.contains("Simple")
        || val
            .get("function")
            .and_then(|f| f.get("threshold"))
            .is_some()
    {
        let func = val.get("function").unwrap_or(val);
        let measurement = func
            .get("measurement")
            .and_then(|v| v.as_str())
            .ok_or("SimpleClassifier missing `function.measurement`")?
            .to_string();
        let threshold = func
            .get("threshold")
            .and_then(|v| v.as_f64())
            .ok_or("SimpleClassifier missing `function.threshold`")?;
        let below = parse_path_class(func.get("pathClassBelow"));
        let equals = parse_path_class(func.get("pathClassEquals"));
        let above = parse_path_class(func.get("pathClassAbove"));
        return Ok(ParsedClassifier::Threshold {
            filter,
            measurement,
            threshold,
            below,
            equals,
            above,
        });
    }

    // 3. OpenCVMLClassifier (RTrees / DTrees)
    let measurements: Vec<String> = val
        .get("featureExtractor")
        .and_then(|fe| fe.get("measurements").or_else(|| fe.get("features")))
        .or_else(|| val.get("measurements"))
        .and_then(|v| v.as_array())
        .ok_or("RTrees classifier missing `featureExtractor.measurements`")?
        .iter()
        .filter_map(|v| v.as_str().map(ToString::to_string))
        .collect();

    let path_classes: Vec<Option<ClassSpec>> = val
        .get("pathClasses")
        .and_then(|v| v.as_array())
        .ok_or("RTrees classifier missing `pathClasses`")?
        .iter()
        .map(|v| parse_path_class(Some(v)))
        .collect();

    // Locate statmodel body: `classifier.statmodel.<opencv_ml_rtrees|...>` or `statmodel` or `forest`
    let statmodel_container = val
        .get("classifier")
        .and_then(|c| c.get("statmodel").or(Some(c)))
        .or_else(|| val.get("statmodel"))
        .or_else(|| val.get("forest"))
        .unwrap_or(val);

    let model_body = if statmodel_container.get("trees").is_some()
        || statmodel_container.get("tree_roots").is_some()
    {
        statmodel_container
    } else if let Some(obj) = statmodel_container.as_object() {
        obj.values()
            .find(|v| v.is_object() && (v.get("trees").is_some() || v.get("tree_roots").is_some()))
            .ok_or("Could not find `trees` or `tree_roots` inside classifier statmodel")?
    } else {
        return Err("Unsupported statmodel format in classifier JSON".into());
    };

    let forest = parse_statmodel_forest(model_body)?;
    Ok(ParsedClassifier::RTrees {
        filter,
        measurements,
        path_classes,
        forest,
    })
}

pub fn load_classifier_file(path: &Path) -> Result<ParsedClassifier, String> {
    let raw = std::fs::read(path)
        .map_err(|e| format!("Failed to read classifier {}: {e}", path.display()))?;
    let val: Value = serde_json::from_slice(&raw)
        .map_err(|e| format!("Invalid classifier JSON {}: {e}", path.display()))?;
    parse_classifier_json(&val)
}

/// Load and parse a classifier JSON file with an in-memory cache keyed by `(path, len, mtime)`
/// so repeated classifications avoid re-reading and re-parsing JSON over SMB (~60 ms -> <0.5 ms).
pub fn load_classifier_file_cached(path: &Path) -> Result<std::sync::Arc<ParsedClassifier>, String> {
    use parking_lot::Mutex;
    use std::sync::{Arc, OnceLock};
    use std::time::UNIX_EPOCH;

    static CACHE: OnceLock<Mutex<HashMap<std::path::PathBuf, (u64, u128, Arc<ParsedClassifier>)>>> =
        OnceLock::new();
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Failed to stat classifier {}: {e}", path.display()))?;
    let len = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some((c_len, c_mt, arc)) = cache.lock().get(path) {
        if *c_len == len && *c_mt == mtime {
            return Ok(Arc::clone(arc));
        }
    }
    let parsed = Arc::new(load_classifier_file(path)?);
    let mut g = cache.lock();
    if g.len() >= 32 {
        g.clear();
    }
    g.insert(path.to_path_buf(), (len, mtime, Arc::clone(&parsed)));
    Ok(parsed)
}

/// Merge two QuPath class names (matching `PathClassTools.mergeClasses`: split on `: `, dedup, preserve base order).
pub fn merge_class_names(base: Option<&str>, additional: &str) -> String {
    let Some(base_str) = base else {
        return additional.to_string();
    };
    if base_str.is_empty() || base_str == additional {
        return additional.to_string();
    }
    let mut parts: Vec<&str> = base_str.split(": ").filter(|s| !s.is_empty()).collect();
    for part in additional.split(": ").filter(|s| !s.is_empty()) {
        if !parts.contains(&part) {
            parts.push(part);
        }
    }
    parts.join(": ")
}

/// Classification execution outcome over a `QpRustStore`.
pub struct ClassificationOutcome {
    pub new_class_indices: Vec<i32>,
    pub updated_classes: Vec<ClassSpec>,
    pub classified_count: usize,
    pub missing_features: Vec<String>,
}

fn ensure_class_id(
    classes: &mut Vec<ClassSpec>,
    name_to_idx: &mut HashMap<String, i32>,
    spec: &ClassSpec,
) -> i32 {
    if let Some(&idx) = name_to_idx.get(&spec.name) {
        return idx;
    }
    let idx = classes.len() as i32;
    let color = if spec.color != -1 {
        spec.color
    } else {
        // Deterministic pleasant palette color if classifier omitted color
        deterministic_class_color(&spec.name)
    };
    classes.push(ClassSpec {
        name: spec.name.clone(),
        color,
    });
    name_to_idx.insert(spec.name.clone(), idx);
    idx
}

pub fn deterministic_class_color(name: &str) -> i32 {
    let mut h: u32 = 2166136261;
    for b in name.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    let r = 80 + ((h >> 16) & 0x7F);
    let g = 80 + ((h >> 8) & 0x7F);
    let b = 80 + (h & 0x7F);
    (0xFF00_0000u32 | (r << 16) | (g << 8) | b) as i32
}

fn canonical_compartment(s: &str) -> Option<&'static str> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nucleus" => Some("nucleus"),
        "cytoplasm" => Some("cytoplasm"),
        "membrane" => Some("membrane"),
        "cell" => Some("cell"),
        _ => None,
    }
}

fn canonical_stat(s: &str) -> Option<&'static str> {
    match s.trim().to_ascii_lowercase().as_str() {
        "mean" => Some("mean"),
        "median" => Some("median"),
        "min" => Some("min"),
        "max" => Some("max"),
        "std.dev." | "std dev" | "stddev" | "std" => Some("stddev"),
        "range" => Some("range"),
        _ => None,
    }
}

/// Normalize a channel/marker label for smart unambiguous matching across naming conventions:
/// strips trailing parenthetical fluorophore tags like `(Opal 480)`, `(DAPI)`, `(AF)`,
/// lowercases, and ignores whitespace/hyphen/underscore separators (`PD-1 (Opal 620)` -> `pd1`,
/// `CD3 (Opal 480)` -> `cd3`, `FOXP3 (Opal 540)` -> `foxp3`, `DAPI  (DAPI)` -> `dapi`).
fn canonical_channel_token(raw: &str) -> String {
    let mut s = raw.trim();
    while let Some(stripped) = s.strip_suffix(')') {
        if let Some(open) = stripped.rfind('(') {
            let prefix = stripped[..open].trim_end();
            if !prefix.is_empty() {
                s = prefix;
                continue;
            }
        }
        break;
    }
    s.chars()
        .filter(|c| !c.is_ascii_whitespace() && *c != '-' && *c != '_')
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Parse a QuPath intensity feature name (v0.6+ `<Comp>: <Ch>: <Stat>`, v0.5 `<Ch>: <Comp>: <Stat>`,
/// or Classic `<Comp>: <Ch> <stat>`) into a canonical `(compartment, channel_token, stat)` key.
fn canonical_intensity_key(name: &str) -> Option<(&'static str, String, &'static str)> {
    let parts: Vec<&str> = name.split(':').map(str::trim).collect();
    if parts.len() == 3 {
        if let (Some(comp), Some(stat)) = (canonical_compartment(parts[0]), canonical_stat(parts[2])) {
            let ch = canonical_channel_token(parts[1]);
            if !ch.is_empty() {
                return Some((comp, ch, stat));
            }
        }
        if let (Some(comp), Some(stat)) = (canonical_compartment(parts[1]), canonical_stat(parts[2])) {
            let ch = canonical_channel_token(parts[0]);
            if !ch.is_empty() {
                return Some((comp, ch, stat));
            }
        }
    } else if parts.len() == 2 {
        if let Some(comp) = canonical_compartment(parts[0]) {
            let rest = parts[1];
            let rest_lc = rest.to_ascii_lowercase();
            // Order longest suffix first so `std dev` / `std.dev.` match before shorter tokens.
            for (suffix, stat) in [
                (" std.dev.", "stddev"),
                (" std dev", "stddev"),
                (" stddev", "stddev"),
                (" median", "median"),
                (" range", "range"),
                (" mean", "mean"),
                (" min", "min"),
                (" max", "max"),
            ] {
                if rest_lc.ends_with(suffix) {
                    let ch = canonical_channel_token(&rest[..rest.len() - suffix.len()]);
                    if !ch.is_empty() {
                        return Some((comp, ch, stat));
                    }
                }
            }
        }
    }
    None
}

fn resolve_col_in_schema(schema: &[String], name: &str) -> i32 {
    if let Some(pos) = schema.iter().position(|s| s == name) {
        return pos as i32;
    }
    if let Some(alt) = swap_legacy_intensity_name(name) {
        if let Some(pos) = schema.iter().position(|s| s == &alt) {
            return pos as i32;
        }
    }
    // Smart marker-name fallback (e.g. `Nucleus: CD3: Mean` <-> `Nucleus: CD3 (Opal 480): Mean`
    // or `Nucleus: CD3 (Opal 480) mean`), accepted ONLY when it resolves unambiguously to 1 column.
    if let Some(target_key) = canonical_intensity_key(name) {
        let mut found: Option<usize> = None;
        for (idx, col_name) in schema.iter().enumerate() {
            if canonical_intensity_key(col_name).as_ref() == Some(&target_key) {
                if found.is_some() {
                    return -1; // Ambiguous match across >= 2 channels — do not guess!
                }
                found = Some(idx);
            }
        }
        if let Some(pos) = found {
            return pos as i32;
        }
    }
    -1
}

/// Apply `classifier` directly over a `QpRustStore`'s mmap'd measurements in parallel.
pub fn run_classifier_on_store(
    store: &QpRustStore,
    schemas: &[Vec<String>],
    existing_classes: &[ClassSpec],
    current_class_indices: &[i32],
    classifier: &ParsedClassifier,
) -> Result<ClassificationOutcome, String> {
    let mut classes: Vec<ClassSpec> = existing_classes.to_vec();
    let mut name_to_idx: HashMap<String, i32> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.clone(), i as i32))
        .collect();

    let objs = store.objects();
    let mut live_idx: Vec<i32> = if current_class_indices.len() == objs.len() {
        current_class_indices.to_vec()
    } else {
        objs.iter().map(|o| o.class_idx).collect()
    };

    let mut leaves = Vec::new();
    flatten_leaves(classifier, &mut leaves);
    if leaves.is_empty() {
        return Ok(ClassificationOutcome {
            new_class_indices: live_idx,
            updated_classes: classes,
            classified_count: 0,
            missing_features: Vec::new(),
        });
    }
    let is_composite = matches!(classifier, ParsedClassifier::Composite(_));
    let mut missing_set: BTreeSet<String> = BTreeSet::new();
    let n_schemas = schemas.len().max(1);

    enum PreparedLeaf {
        Threshold {
            filter: ObjectFilter,
            col_per_schema: Vec<i32>,
            threshold: f64,
            below_id: i32,
            equals_id: i32,
            above_id: i32,
        },
        RTrees {
            filter: ObjectFilter,
            n_active: usize,
            col_maps: Vec<i32>,
            class_ids: Vec<i32>,
            forest: PreparedForest,
        },
    }

    let meas = store.meas_seg();
    let dom_sid = store.dominant_schema_idx();
    let rows_free_of_f32_max = !store.has_f32_max();
    let mut max_rtrees_classes = 0usize;
    let mut prepared: Vec<PreparedLeaf> = Vec::with_capacity(leaves.len());
    for leaf in &leaves {
        match leaf {
            ParsedClassifier::Threshold {
                filter,
                measurement,
                threshold,
                below,
                equals,
                above,
            } => {
                let col_per_schema: Vec<i32> = if schemas.is_empty() {
                    vec![-1]
                } else {
                    schemas
                        .iter()
                        .map(|sc| resolve_col_in_schema(sc, measurement))
                        .collect()
                };
                if col_per_schema.iter().all(|&c| c < 0) {
                    missing_set.insert(measurement.clone());
                }
                let below_id = below
                    .as_ref()
                    .map(|s| ensure_class_id(&mut classes, &mut name_to_idx, s))
                    .unwrap_or(-1);
                let equals_id = equals
                    .as_ref()
                    .map(|s| ensure_class_id(&mut classes, &mut name_to_idx, s))
                    .unwrap_or(-1);
                let above_id = above
                    .as_ref()
                    .map(|s| ensure_class_id(&mut classes, &mut name_to_idx, s))
                    .unwrap_or(-1);
                prepared.push(PreparedLeaf::Threshold {
                    filter: *filter,
                    col_per_schema,
                    threshold: *threshold,
                    below_id,
                    equals_id,
                    above_id,
                });
            }
            ParsedClassifier::RTrees {
                filter,
                measurements,
                path_classes,
                forest,
            } => {
                let n_active = measurements.len();
                let mut col_maps = vec![-1i32; n_schemas * n_active];
                let mut found_anywhere = vec![false; n_active];
                for (sid, sc) in schemas.iter().enumerate() {
                    for (fi, feat_name) in measurements.iter().enumerate() {
                        let col = resolve_col_in_schema(sc, feat_name);
                        col_maps[sid * n_active + fi] = col;
                        if col >= 0 {
                            found_anywhere[fi] = true;
                        }
                    }
                }
                for (fi, &ok) in found_anywhere.iter().enumerate() {
                    if !ok {
                        missing_set.insert(measurements[fi].clone());
                    }
                }
                let class_ids: Vec<i32> = path_classes
                    .iter()
                    .map(|opt| {
                        opt.as_ref()
                            .map(|spec| ensure_class_id(&mut classes, &mut name_to_idx, spec))
                            .unwrap_or(-1)
                    })
                    .collect();
                let dom_cmap = if dom_sid >= 0 && (dom_sid as usize) < n_schemas && n_active > 0 {
                    let su = dom_sid as usize;
                    Some(&col_maps[su * n_active..(su + 1) * n_active])
                } else {
                    None
                };
                let prep_forest = PreparedForest::new(
                    n_active,
                    &forest.tree_roots,
                    &forest.node_feat,
                    &forest.node_thresh,
                    &forest.node_left,
                    &forest.node_right,
                    &forest.node_missing_child,
                    &forest.node_class_idx,
                    forest.node_missing_subst.as_deref(),
                    &forest.class_labels,
                    dom_cmap,
                )
                .map_err(|rc| format!("Native RTrees classifier preparation failed (code {rc})"))?;
                max_rtrees_classes = max_rtrees_classes.max(prep_forest.n_classes());
                prepared.push(PreparedLeaf::RTrees {
                    filter: *filter,
                    n_active,
                    col_maps,
                    class_ids,
                    forest: prep_forest,
                });
            }
            ParsedClassifier::Composite(_) => {}
        }
    }

    // Precompute a 256-entry lookup table of whether `o.kind` matches ANY leaf filter (O(1) branchless!)
    let mut kind_matches_any = [false; 256];
    for (k, slot) in kind_matches_any.iter_mut().enumerate() {
        *slot = prepared.iter().any(|l| match l {
            PreparedLeaf::Threshold { filter, .. } | PreparedLeaf::RTrees { filter, .. } => {
                filter.matches_kind(k as u8)
            }
        });
    }

    qupath_rust_core::init_rayon_once();
    const CHUNK: usize = 4096;
    const MICRO: usize = 512;
    let reset_existing = !is_composite;

    // Phase 1: L2-cache-blocked parallel evaluation over 4,096-object chunks processed in 512-cell
    // micro-batches, OUTER-looping over one forest/leaf at a time:
    // - 512 cells' measurements (~440 KB) + 1 compact 12-byte forest (~150-250 KB) fit SIMULTANEOUSLY
    //   inside each CPU core's 1 MB L2 cache (eliminating the 8-9-forest L2 thrashing!), and
    // - `eval_flat_batch` walks 4 cells in lockstep per tree for 4x memory-level parallelism!
    let chunk_results: Vec<(usize, Vec<Vec<i32>>)> = objs
        .par_chunks(CHUNK)
        .zip(live_idx.par_chunks_mut(CHUNK))
        .map(|(obj_chunk, out_chunk)| {
            let mut touched_cnt = 0usize;
            let mut combo_map: HashMap<Vec<i32>, u32> = HashMap::new();
            let mut combos: Vec<Vec<i32>> = Vec::new();
            let mut votes_buf: Vec<u32> = vec![0u32; max_rtrees_classes.max(1)];

            // Tiny L1-resident scratch buffers reused across every 512-cell micro-batch
            let mut active_local: Vec<usize> = Vec::with_capacity(MICRO);
            let mut batch_rows: Vec<&[f32]> = Vec::with_capacity(MICRO);
            let mut batch_sids: Vec<i32> = Vec::with_capacity(MICRO);
            let mut leaf_in_idx: Vec<usize> = Vec::with_capacity(MICRO);
            let mut leaf_rows: Vec<&[f32]> = Vec::with_capacity(MICRO);
            let mut leaf_cmaps: Vec<&[i32]> = Vec::with_capacity(MICRO);
            let mut leaf_sids: Vec<i32> = Vec::with_capacity(MICRO);
            let mut leaf_labels: Vec<i32> = Vec::with_capacity(MICRO);

            let mut cur_cls = [-1i32; MICRO];
            let mut obj_touched = [false; MICRO];
            let mut seqs: Vec<Vec<i32>> = (0..MICRO).map(|_| Vec::new()).collect();

            let mut m_start = 0usize;
            while m_start < obj_chunk.len() {
                let m_end = (m_start + MICRO).min(obj_chunk.len());
                let m_len = m_end - m_start;
                active_local.clear();
                batch_rows.clear();
                batch_sids.clear();

                for rel in 0..m_len {
                    let o = &obj_chunk[m_start + rel];
                    if !kind_matches_any[o.kind as usize] {
                        continue;
                    }
                    let slot = active_local.len();
                    active_local.push(rel);
                    cur_cls[slot] = -1;
                    obj_touched[slot] = reset_existing;
                    seqs[slot].clear();
                    let sid = o.meas_schema_idx;
                    if sid >= 0 && (sid as usize) < n_schemas {
                        batch_rows.push(
                            meas.get_range(o.meas_off as usize, o.meas_len as usize)
                                .unwrap_or(&[]),
                        );
                        batch_sids.push(sid);
                    } else {
                        batch_rows.push(&[]);
                        batch_sids.push(-1);
                    }
                }

                let n_act = active_local.len();
                if n_act == 0 {
                    m_start = m_end;
                    continue;
                }

                // Helper closure to apply one predicted `add_id` to slot `s`
                #[inline(always)]
                fn apply_add(
                    slot: usize,
                    add_id: i32,
                    cur_cls: &mut [i32; MICRO],
                    obj_touched: &mut [bool; MICRO],
                    seqs: &mut [Vec<i32>],
                ) {
                    if add_id < 0 {
                        return;
                    }
                    obj_touched[slot] = true;
                    let seq = &mut seqs[slot];
                    if seq.is_empty() {
                        let cur = cur_cls[slot];
                        if cur < 0 || cur == add_id {
                            cur_cls[slot] = add_id;
                        } else {
                            seq.push(cur);
                            seq.push(add_id);
                        }
                    } else if *seq.last().unwrap() != add_id {
                        seq.push(add_id);
                    }
                }

                for leaf in &prepared {
                    match leaf {
                        PreparedLeaf::Threshold {
                            filter,
                            col_per_schema,
                            threshold,
                            below_id,
                            equals_id,
                            above_id,
                        } => {
                            for s in 0..n_act {
                                let o = &obj_chunk[m_start + active_local[s]];
                                let sid = batch_sids[s];
                                if sid < 0 || !filter.matches_kind(o.kind) {
                                    continue;
                                }
                                if (sid as usize) >= col_per_schema.len() {
                                    continue;
                                }
                                let col = col_per_schema[sid as usize];
                                let row = batch_rows[s];
                                if col < 0 || (col as usize) >= row.len() {
                                    continue;
                                }
                                let val = unsafe { *row.get_unchecked(col as usize) } as f64;
                                if !val.is_finite() {
                                    continue;
                                }
                                let add_id = if val > *threshold {
                                    *above_id
                                } else if val < *threshold {
                                    *below_id
                                } else {
                                    *equals_id
                                };
                                apply_add(s, add_id, &mut cur_cls, &mut obj_touched, &mut seqs);
                            }
                        }
                        PreparedLeaf::RTrees {
                            filter,
                            n_active,
                            col_maps,
                            class_ids,
                            forest,
                        } => {
                            leaf_in_idx.clear();
                            leaf_rows.clear();
                            leaf_cmaps.clear();
                            leaf_sids.clear();
                            for s in 0..n_act {
                                let o = &obj_chunk[m_start + active_local[s]];
                                let sid = batch_sids[s];
                                if sid < 0 || !filter.matches_kind(o.kind) {
                                    continue;
                                }
                                leaf_in_idx.push(s);
                                leaf_rows.push(batch_rows[s]);
                                leaf_sids.push(sid);
                                if *n_active == 0 {
                                    leaf_cmaps.push(&[][..]);
                                } else {
                                    let su = sid as usize;
                                    leaf_cmaps.push(&col_maps[su * *n_active..(su + 1) * *n_active]);
                                }
                            }
                            if leaf_in_idx.is_empty() {
                                continue;
                            }
                            leaf_labels.resize(leaf_in_idx.len(), -1);
                            forest.eval_flat_batch_dominant(
                                &leaf_rows,
                                &leaf_cmaps,
                                &leaf_sids,
                                dom_sid,
                                rows_free_of_f32_max,
                                &mut leaf_labels,
                                &mut votes_buf,
                            );
                            for (&s, &lbl) in leaf_in_idx.iter().zip(leaf_labels.iter()) {
                                let add_id = if lbl >= 0 && (lbl as usize) < class_ids.len() {
                                    class_ids[lbl as usize]
                                } else {
                                    -1
                                };
                                apply_add(s, add_id, &mut cur_cls, &mut obj_touched, &mut seqs);
                            }
                        }
                    }
                }

                for s in 0..n_act {
                    if obj_touched[s] {
                        touched_cnt += 1;
                    }
                    let out_slot = &mut out_chunk[m_start + active_local[s]];
                    let seq = &seqs[s];
                    if seq.is_empty() {
                        *out_slot = cur_cls[s];
                    } else {
                        let cid = if let Some(&existing) = combo_map.get(seq) {
                            existing
                        } else {
                            let id = combos.len() as u32;
                            combos.push(seq.clone());
                            combo_map.insert(seq.clone(), id);
                            id
                        };
                        *out_slot = -(cid as i32) - 2;
                    }
                }

                m_start = m_end;
            }
            (touched_cnt, combos)
        })
        .collect();

    let classified_count: usize = chunk_results.iter().map(|(cnt, _)| *cnt).sum();
    let any_combos = chunk_results.iter().any(|(_, c)| !c.is_empty());

    // Phase 2 & 3: Resolve only the tiny set of distinct multi-marker phenotypes sequentially using
    // the exact `merge_class_names` semantics, then patch sentinel entries in parallel.
    if any_combos {
        let mut merge_cache: HashMap<(i32, i32), i32> = HashMap::new();
        let remaps: Vec<Vec<i32>> = chunk_results
            .into_iter()
            .map(|(_, combos)| {
                combos
                    .into_iter()
                    .map(|seq| {
                        let mut cur = seq[0];
                        for &add_id in &seq[1..] {
                            if cur < 0 || cur == add_id {
                                cur = add_id;
                            } else if let Some(&cached) = merge_cache.get(&(cur, add_id)) {
                                cur = cached;
                            } else {
                                let base_name = classes.get(cur as usize).map(|c| c.name.as_str());
                                let add_name = classes
                                    .get(add_id as usize)
                                    .map(|c| c.name.as_str())
                                    .unwrap_or("");
                                let merged_name = merge_class_names(base_name, add_name);
                                let merged_color = classes
                                    .get(add_id as usize)
                                    .map(|c| c.color)
                                    .unwrap_or(-1);
                                let mid = ensure_class_id(
                                    &mut classes,
                                    &mut name_to_idx,
                                    &ClassSpec {
                                        name: merged_name,
                                        color: merged_color,
                                    },
                                );
                                merge_cache.insert((cur, add_id), mid);
                                cur = mid;
                            }
                        }
                        cur
                    })
                    .collect()
            })
            .collect();

        live_idx
            .par_chunks_mut(CHUNK)
            .zip(remaps.par_iter())
            .for_each(|(out_chunk, remap)| {
                if remap.is_empty() {
                    return;
                }
                for slot in out_chunk.iter_mut() {
                    if *slot <= -2 {
                        let idx = (-*slot - 2) as usize;
                        if let Some(&resolved) = remap.get(idx) {
                            *slot = resolved;
                        }
                    }
                }
            });
    }

    Ok(ClassificationOutcome {
        new_class_indices: live_idx,
        updated_classes: classes,
        classified_count,
        missing_features: missing_set.into_iter().collect(),
    })
}

fn flatten_leaves<'a>(c: &'a ParsedClassifier, out: &mut Vec<&'a ParsedClassifier>) {
    match c {
        ParsedClassifier::Composite(list) => {
            for item in list {
                flatten_leaves(item, out);
            }
        }
        other => out.push(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_marker_matching_resolves_opal_case_hyphen_and_classic_variants() {
        let schema = vec![
            "Nucleus: Area".to_string(),
            "Nucleus: DAPI  (DAPI): Mean".to_string(),
            "Nucleus: CD3 (Opal 480): Mean".to_string(),
            "Cell: PD-1 (Opal 620) std dev".to_string(),
            "Cytoplasm: FOXP3 (Opal 540): Median".to_string(),
            "Cell: Autofluorescence (AF): Mean".to_string(),
        ];

        assert_eq!(resolve_col_in_schema(&schema, "Nucleus: DAPI: Mean"), 1);
        assert_eq!(resolve_col_in_schema(&schema, "DAPI: Nucleus: Mean"), 1);
        assert_eq!(resolve_col_in_schema(&schema, "Nucleus: CD3: Mean"), 2);
        assert_eq!(resolve_col_in_schema(&schema, "CD3: Nucleus: Mean"), 2);
        assert_eq!(resolve_col_in_schema(&schema, "Nucleus: CD3 mean"), 2);
        assert_eq!(resolve_col_in_schema(&schema, "Cell: PD1: Std.Dev."), 3);
        assert_eq!(resolve_col_in_schema(&schema, "PD-1: Cell: Std.Dev."), 3);
        assert_eq!(resolve_col_in_schema(&schema, "Cytoplasm: Foxp3: Median"), 4);
        assert_eq!(resolve_col_in_schema(&schema, "Cell: Autofluorescence: Mean"), 5);
        assert_eq!(resolve_col_in_schema(&schema, "Nucleus: CD8: Mean"), -1);
    }

    #[test]
    fn smart_marker_matching_rejects_ambiguous_channels() {
        let ambiguous = vec![
            "Nucleus: CD3 (Opal 480): Mean".to_string(),
            "Nucleus: CD3 (Opal 520): Mean".to_string(),
        ];
        // Exact match still works
        assert_eq!(resolve_col_in_schema(&ambiguous, "Nucleus: CD3 (Opal 520): Mean"), 1);
        // Bare `CD3` is ambiguous between Opal 480 and Opal 520 -> must return -1
        assert_eq!(resolve_col_in_schema(&ambiguous, "Nucleus: CD3: Mean"), -1);
    }
}
