// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Parallel native RTrees / DTrees object classifier engine.
//!
//! Evaluates compiled flat decision forests in parallel via Rayon directly over
//! zero-copy mmap'd `.qprust` measurement buffers (`qupath_classify_rtrees_flat`)
//! or contiguous row-major `f32` feature matrices (`qupath_classify_rtrees_dense`),
//! preserving 100% bit-exact parity with OpenCV 4.11.0 `ml::RTrees` / `ml::DTrees`.

use rayon::prelude::*;

const PARALLEL_ROW_THRESHOLD: usize = 1024;
const PARALLEL_CHUNK_ROWS: usize = 2048;
const STACK_MAX_CLASSES: usize = 64;

/// Cache-compact 24-byte tree node (2+ nodes per 64-byte cache line).
#[derive(Clone, Copy)]
struct FlatNode {
    feat: i32,
    thresh: f32,
    left: i32,
    right: i32,
    missing_child: i32,
    class_idx: i32,
}

struct CompiledForestView<'a> {
    roots: Vec<usize>,
    nodes: Vec<FlatNode>,
    missing_subst: Option<&'a [f32]>,
    n_classes: usize,
    class_labels: &'a [i32],
}

/// Build and validate a compact cache-friendly forest representation, checking all nodes
/// reachable from `tree_roots` for bounds safety and acyclicity.
unsafe fn build_forest_view<'a>(
    n_trees: usize,
    tree_roots_ptr: *const i32,
    n_nodes: usize,
    node_feat_ptr: *const i32,
    node_thresh_ptr: *const f32,
    node_left_ptr: *const i32,
    node_right_ptr: *const i32,
    node_missing_child_ptr: *const i32,
    node_class_idx_ptr: *const i32,
    node_missing_subst_ptr: *const f32,
    n_classes: usize,
    class_labels_ptr: *const i32,
    max_feat_exclusive: usize,
) -> Result<CompiledForestView<'a>, i32> {
    if n_trees == 0 || n_nodes == 0 || n_classes == 0 {
        return Err(-1);
    }
    if tree_roots_ptr.is_null()
        || node_feat_ptr.is_null()
        || node_thresh_ptr.is_null()
        || node_left_ptr.is_null()
        || node_right_ptr.is_null()
        || node_missing_child_ptr.is_null()
        || node_class_idx_ptr.is_null()
        || class_labels_ptr.is_null()
    {
        return Err(-2);
    }

    let raw_roots = unsafe { std::slice::from_raw_parts(tree_roots_ptr, n_trees) };
    let node_feat = unsafe { std::slice::from_raw_parts(node_feat_ptr, n_nodes) };
    let node_thresh = unsafe { std::slice::from_raw_parts(node_thresh_ptr, n_nodes) };
    let node_left = unsafe { std::slice::from_raw_parts(node_left_ptr, n_nodes) };
    let node_right = unsafe { std::slice::from_raw_parts(node_right_ptr, n_nodes) };
    let node_missing = unsafe { std::slice::from_raw_parts(node_missing_child_ptr, n_nodes) };
    let node_class_idx = unsafe { std::slice::from_raw_parts(node_class_idx_ptr, n_nodes) };
    let class_labels = unsafe { std::slice::from_raw_parts(class_labels_ptr, n_classes) };
    let missing_subst = if node_missing_subst_ptr.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(node_missing_subst_ptr, n_nodes) })
    };

    let mut roots = Vec::with_capacity(n_trees);
    for &r in raw_roots {
        if r < 0 || (r as usize) >= n_nodes {
            return Err(-3);
        }
        roots.push(r as usize);
    }

    let mut nodes = Vec::with_capacity(n_nodes);
    for i in 0..n_nodes {
        nodes.push(FlatNode {
            feat: node_feat[i],
            thresh: node_thresh[i],
            left: node_left[i],
            right: node_right[i],
            missing_child: node_missing[i],
            class_idx: node_class_idx[i],
        });
    }

    // Validate all nodes reachable from roots (bounds + acyclicity via 3-color DFS)
    // state: 0 = unvisited, 1 = on stack (cycle), 2 = validated
    let mut state = vec![0u8; n_nodes];
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(64);
    for &root in &roots {
        if state[root] == 2 {
            continue;
        }
        stack.push((root, false));
        while let Some((n, expanded)) = stack.pop() {
            if expanded {
                state[n] = 2;
                continue;
            }
            if state[n] == 2 {
                continue;
            }
            if state[n] == 1 {
                return Err(-5); // Cycle detected
            }
            state[n] = 1;
            let node = nodes[n];
            if node.left < 0 {
                if node.class_idx < 0 || (node.class_idx as usize) >= n_classes {
                    return Err(-4);
                }
                state[n] = 2;
            } else {
                if node.feat < 0 || (node.feat as usize) >= max_feat_exclusive {
                    return Err(-4);
                }
                let l = node.left;
                let r = node.right;
                let m = node.missing_child;
                if l < 0
                    || (l as usize) >= n_nodes
                    || r < 0
                    || (r as usize) >= n_nodes
                    || m < 0
                    || (m as usize) >= n_nodes
                {
                    return Err(-4);
                }
                stack.push((n, true));
                let lu = l as usize;
                let ru = r as usize;
                let mu = m as usize;
                if state[lu] == 1 || state[ru] == 1 || state[mu] == 1 {
                    return Err(-5);
                }
                if state[lu] == 0 {
                    stack.push((lu, false));
                }
                if state[ru] == 0 {
                    stack.push((ru, false));
                }
                if state[mu] == 0 {
                    stack.push((mu, false));
                }
            }
        }
    }

    Ok(CompiledForestView {
        roots,
        nodes,
        missing_subst,
        n_classes,
        class_labels,
    })
}

/// Evaluate a single sample row against the compiled forest.
/// Matches OpenCV 4.11.0 `DTreesImpl::predictTrees` bit-for-bit:
/// - `val == f32::MAX`: substitute `missing_subst[n]` if present, else jump to `node.missing_child`
/// - `val.is_nan()`: `val == f32::MAX` is false and `val <= thresh` is false -> branches to `node.right`
/// - Tie-breaking across trees: lowest `class_idx` wins (`votes[c] > best_votes`).
#[inline(always)]
fn eval_row<F>(
    forest: &CompiledForestView<'_>,
    read_feat: F,
    votes_buf: &mut [u32],
    fill_votes_for_single_tree: bool,
) -> (i32, u32)
where
    F: Fn(usize) -> f32,
{
    let nodes = &forest.nodes;
    let roots = &forest.roots;
    let n_trees = roots.len();
    let n_classes = forest.n_classes;
    let missing_subst = forest.missing_subst;

    if n_trees == 1 {
        let mut n = roots[0];
        loop {
            let node = unsafe { *nodes.get_unchecked(n) };
            if node.left < 0 {
                let cidx = node.class_idx as usize;
                if fill_votes_for_single_tree {
                    votes_buf[..n_classes].fill(0);
                    unsafe {
                        *votes_buf.get_unchecked_mut(cidx) = 1;
                    }
                }
                let label = unsafe { *forest.class_labels.get_unchecked(cidx) };
                return (label, 1);
            }
            let mut val = read_feat(node.feat as usize);
            if val == f32::MAX {
                if let Some(msub) = missing_subst {
                    val = unsafe { *msub.get_unchecked(n) };
                    n = if val <= node.thresh {
                        node.left as usize
                    } else {
                        node.right as usize
                    };
                } else {
                    n = node.missing_child as usize;
                }
            } else {
                n = if val <= node.thresh {
                    node.left as usize
                } else {
                    node.right as usize
                };
            }
        }
    }

    votes_buf[..n_classes].fill(0);
    for &root in roots {
        let mut n = root;
        loop {
            let node = unsafe { *nodes.get_unchecked(n) };
            if node.left < 0 {
                let cidx = node.class_idx as usize;
                unsafe {
                    *votes_buf.get_unchecked_mut(cidx) += 1;
                }
                break;
            }
            let mut val = read_feat(node.feat as usize);
            if val == f32::MAX {
                if let Some(msub) = missing_subst {
                    val = unsafe { *msub.get_unchecked(n) };
                    n = if val <= node.thresh {
                        node.left as usize
                    } else {
                        node.right as usize
                    };
                } else {
                    n = node.missing_child as usize;
                }
            } else {
                n = if val <= node.thresh {
                    node.left as usize
                } else {
                    node.right as usize
                };
            }
        }
    }

    let mut best_idx = 0usize;
    let mut best_votes = votes_buf[0];
    for c in 1..n_classes {
        let v = votes_buf[c];
        if v > best_votes {
            best_votes = v;
            best_idx = c;
        }
    }
    let label = unsafe { *forest.class_labels.get_unchecked(best_idx) };
    (label, best_votes)
}

/// Ultra-compact 12-byte node (5.3 nodes per 64-byte cache line!) used when `missing_subst` is
/// absent and `missing_child == right` for every internal node (standard OpenCV RTrees).
/// - `left < 0`: leaf node; `class_idx = !(left) as usize`
/// - `left >= 0`: internal node; `right` is right child index, `feat` is pre-baked column index
///   (`-1` if missing) or feature index (`0..n_active`).
#[derive(Clone, Copy)]
#[repr(C)]
struct CompactNode {
    thresh: f32,
    left: i32,
    /// Low 20 bits: `right` child index (< 1,048,576). High 12 bits (signed): `feat` (`-1..2047`).
    right_and_feat: u32,
}

impl CompactNode {
    #[inline(always)]
    fn try_from_flat(nd: FlatNode) -> Option<Self> {
        if nd.left < 0 {
            Some(Self {
                thresh: 0.0,
                left: !nd.class_idx,
                right_and_feat: 0,
            })
        } else {
            if nd.right < 0 || nd.right >= (1 << 20) || nd.feat < -1 || nd.feat >= 2047 {
                return None;
            }
            let feat_enc = ((nd.feat + 1) as u32) & 0xFFF;
            Some(Self {
                thresh: nd.thresh,
                left: nd.left,
                right_and_feat: (nd.right as u32) | (feat_enc << 20),
            })
        }
    }

    #[inline(always)]
    fn right(self) -> usize {
        (self.right_and_feat & 0xF_FFFF) as usize
    }

    #[inline(always)]
    fn feat(self) -> i32 {
        ((self.right_and_feat >> 20) as i32) - 1
    }
}

/// Owned, pre-validated decision forest for L2-cache-blocked multi-forest evaluation.
pub struct PreparedForest {
    roots: Vec<usize>,
    nodes: Vec<FlatNode>,
    /// Populated when `missing_subst` is `None` and every internal node has `missing_child == right`
    /// with finite `thresh < f32::MAX` (2× smaller footprint, zero `f32::MAX` branch!).
    compact_nodes: Option<Vec<CompactNode>>,
    missing_subst: Option<Vec<f32>>,
    n_classes: usize,
    class_labels: Vec<i32>,
    /// When `true`, `node.feat` already holds the pre-resolved column index for schema 0 (`-1` if missing).
    prebaked_single_schema: bool,
}

impl PreparedForest {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_active: usize,
        tree_roots: &[i32],
        node_feat: &[i32],
        node_thresh: &[f32],
        node_left: &[i32],
        node_right: &[i32],
        node_missing_child: &[i32],
        node_class_idx: &[i32],
        node_missing_subst: Option<&[f32]>,
        class_labels: &[i32],
        single_schema_col_map: Option<&[i32]>,
    ) -> Result<Self, i32> {
        let n_nodes = node_feat.len();
        if node_thresh.len() != n_nodes
            || node_left.len() != n_nodes
            || node_right.len() != n_nodes
            || node_missing_child.len() != n_nodes
            || node_class_idx.len() != n_nodes
        {
            return Err(-2);
        }
        if let Some(ms) = node_missing_subst {
            if ms.len() != n_nodes {
                return Err(-2);
            }
        }
        let view = unsafe {
            build_forest_view(
                tree_roots.len(),
                tree_roots.as_ptr(),
                n_nodes,
                node_feat.as_ptr(),
                node_thresh.as_ptr(),
                node_left.as_ptr(),
                node_right.as_ptr(),
                node_missing_child.as_ptr(),
                node_class_idx.as_ptr(),
                node_missing_subst.map_or(std::ptr::null(), |s| s.as_ptr()),
                class_labels.len(),
                class_labels.as_ptr(),
                n_active,
            )?
        };
        let mut nodes = view.nodes;
        let prebaked_single_schema = if let Some(cmap) = single_schema_col_map {
            if cmap.len() >= n_active {
                for nd in &mut nodes {
                    if nd.left >= 0 {
                        nd.feat = cmap[nd.feat as usize];
                    }
                }
                true
            } else {
                false
            }
        } else {
            false
        };

        let compact_nodes = if node_missing_subst.is_none()
            && nodes
                .iter()
                .all(|nd| nd.left < 0 || (nd.missing_child == nd.right && nd.thresh < f32::MAX))
        {
            nodes
                .iter()
                .copied()
                .map(CompactNode::try_from_flat)
                .collect::<Option<Vec<CompactNode>>>()
        } else {
            None
        };

        Ok(Self {
            roots: view.roots,
            nodes,
            compact_nodes,
            missing_subst: node_missing_subst.map(|s| s.to_vec()),
            n_classes: view.n_classes,
            class_labels: class_labels.to_vec(),
            prebaked_single_schema,
        })
    }

    #[inline]
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    /// Evaluate a micro-batch of cells against this single forest so the forest's compact 12-byte
    /// nodes stay 100% resident in L2 cache and 4-wide ILP hides tree-walk memory latency.
    #[inline]
    pub fn eval_flat_batch(
        &self,
        rows: &[&[f32]],
        cmaps: &[&[i32]],
        out_labels: &mut [i32],
        votes_buf: &mut [u32],
    ) {
        let n = rows.len();
        if let Some(ref cnodes) = self.compact_nodes {
            if self.prebaked_single_schema && self.n_classes == 2 && self.roots.len() > 1 {
                self.eval_batch_compact_binary_prebaked(cnodes, rows, out_labels);
                return;
            }
            if self.prebaked_single_schema {
                for i in 0..n {
                    out_labels[i] =
                        self.eval_one_compact_prebaked(cnodes, rows[i], votes_buf);
                }
                return;
            }
        }
        for i in 0..n {
            out_labels[i] = self.eval_flat_row(rows[i], cmaps[i], votes_buf);
        }
    }

    /// Ultra-fast 4-wide ILP batch evaluator for pre-baked single-schema binary forests using
    /// 12-byte `CompactNode`s with exact majority early-exit.
    #[inline]
    fn eval_batch_compact_binary_prebaked(
        &self,
        cnodes: &[CompactNode],
        rows: &[&[f32]],
        out_labels: &mut [i32],
    ) {
        let roots = &self.roots;
        let n_trees = roots.len();
        let need0 = n_trees.div_ceil(2) as u32;
        let need1 = (n_trees / 2 + 1) as u32;
        let lbl0 = self.class_labels[0];
        let lbl1 = self.class_labels[1];

        #[inline(always)]
        fn walk_one(cnodes: &[CompactNode], root: usize, row: &[f32]) -> i32 {
            let rlen = row.len();
            let mut n = root;
            loop {
                let nd = unsafe { *cnodes.get_unchecked(n) };
                if nd.left < 0 {
                    return !nd.left;
                }
                let col = nd.feat();
                let val = if col >= 0 && (col as usize) < rlen {
                    unsafe { *row.get_unchecked(col as usize) }
                } else {
                    f32::NAN
                };
                n = if val <= nd.thresh {
                    nd.left as usize
                } else {
                    nd.right()
                };
            }
        }

        let mut i = 0usize;
        let n = rows.len();
        while i + 4 <= n {
            let r0 = rows[i];
            let r1 = rows[i + 1];
            let r2 = rows[i + 2];
            let r3 = rows[i + 3];
            let (l0, l1, l2, l3) = (r0.len(), r1.len(), r2.len(), r3.len());
            let (mut v0_0, mut v0_1) = (0u32, 0u32);
            let (mut v1_0, mut v1_1) = (0u32, 0u32);
            let (mut v2_0, mut v2_1) = (0u32, 0u32);
            let (mut v3_0, mut v3_1) = (0u32, 0u32);
            let (mut d0, mut d1, mut d2, mut d3) = (false, false, false, false);

            for &root in roots {
                // Step all 4 active cells in lockstep through `root` for 4× memory-level parallelism
                let mut n0 = root;
                let mut n1 = root;
                let mut n2 = root;
                let mut n3 = root;
                let mut a0 = !d0;
                let mut a1 = !d1;
                let mut a2 = !d2;
                let mut a3 = !d3;
                while a0 | a1 | a2 | a3 {
                    if a0 {
                        let nd = unsafe { *cnodes.get_unchecked(n0) };
                        if nd.left < 0 {
                            if !nd.left == 0 {
                                v0_0 += 1;
                                if v0_0 >= need0 {
                                    d0 = true;
                                }
                            } else {
                                v0_1 += 1;
                                if v0_1 >= need1 {
                                    d0 = true;
                                }
                            }
                            a0 = false;
                        } else {
                            let c = nd.feat();
                            let val = if c >= 0 && (c as usize) < l0 {
                                unsafe { *r0.get_unchecked(c as usize) }
                            } else {
                                f32::NAN
                            };
                            n0 = if val <= nd.thresh { nd.left as usize } else { nd.right() };
                        }
                    }
                    if a1 {
                        let nd = unsafe { *cnodes.get_unchecked(n1) };
                        if nd.left < 0 {
                            if !nd.left == 0 {
                                v1_0 += 1;
                                if v1_0 >= need0 {
                                    d1 = true;
                                }
                            } else {
                                v1_1 += 1;
                                if v1_1 >= need1 {
                                    d1 = true;
                                }
                            }
                            a1 = false;
                        } else {
                            let c = nd.feat();
                            let val = if c >= 0 && (c as usize) < l1 {
                                unsafe { *r1.get_unchecked(c as usize) }
                            } else {
                                f32::NAN
                            };
                            n1 = if val <= nd.thresh { nd.left as usize } else { nd.right() };
                        }
                    }
                    if a2 {
                        let nd = unsafe { *cnodes.get_unchecked(n2) };
                        if nd.left < 0 {
                            if !nd.left == 0 {
                                v2_0 += 1;
                                if v2_0 >= need0 {
                                    d2 = true;
                                }
                            } else {
                                v2_1 += 1;
                                if v2_1 >= need1 {
                                    d2 = true;
                                }
                            }
                            a2 = false;
                        } else {
                            let c = nd.feat();
                            let val = if c >= 0 && (c as usize) < l2 {
                                unsafe { *r2.get_unchecked(c as usize) }
                            } else {
                                f32::NAN
                            };
                            n2 = if val <= nd.thresh { nd.left as usize } else { nd.right() };
                        }
                    }
                    if a3 {
                        let nd = unsafe { *cnodes.get_unchecked(n3) };
                        if nd.left < 0 {
                            if !nd.left == 0 {
                                v3_0 += 1;
                                if v3_0 >= need0 {
                                    d3 = true;
                                }
                            } else {
                                v3_1 += 1;
                                if v3_1 >= need1 {
                                    d3 = true;
                                }
                            }
                            a3 = false;
                        } else {
                            let c = nd.feat();
                            let val = if c >= 0 && (c as usize) < l3 {
                                unsafe { *r3.get_unchecked(c as usize) }
                            } else {
                                f32::NAN
                            };
                            n3 = if val <= nd.thresh { nd.left as usize } else { nd.right() };
                        }
                    }
                }
                if d0 & d1 & d2 & d3 {
                    break;
                }
            }
            out_labels[i] = if v0_0 >= v0_1 { lbl0 } else { lbl1 };
            out_labels[i + 1] = if v1_0 >= v1_1 { lbl0 } else { lbl1 };
            out_labels[i + 2] = if v2_0 >= v2_1 { lbl0 } else { lbl1 };
            out_labels[i + 3] = if v3_0 >= v3_1 { lbl0 } else { lbl1 };
            i += 4;
        }
        while i < n {
            let row = rows[i];
            let mut v0 = 0u32;
            let mut v1 = 0u32;
            for &root in roots {
                if walk_one(cnodes, root, row) == 0 {
                    v0 += 1;
                    if v0 >= need0 {
                        break;
                    }
                } else {
                    v1 += 1;
                    if v1 >= need1 {
                        break;
                    }
                }
            }
            out_labels[i] = if v0 >= v1 { lbl0 } else { lbl1 };
            i += 1;
        }
    }

    #[inline(always)]
    fn eval_one_compact_prebaked(
        &self,
        cnodes: &[CompactNode],
        row_slice: &[f32],
        votes_buf: &mut [u32],
    ) -> i32 {
        let rlen = row_slice.len();
        let n_classes = self.n_classes;
        if self.roots.len() == 1 {
            let mut n = self.roots[0];
            loop {
                let nd = unsafe { *cnodes.get_unchecked(n) };
                if nd.left < 0 {
                    return unsafe { *self.class_labels.get_unchecked((!nd.left) as usize) };
                }
                let col = nd.feat();
                let val = if col >= 0 && (col as usize) < rlen {
                    unsafe { *row_slice.get_unchecked(col as usize) }
                } else {
                    f32::NAN
                };
                n = if val <= nd.thresh { nd.left as usize } else { nd.right() };
            }
        }
        votes_buf[..n_classes].fill(0);
        for &root in &self.roots {
            let mut n = root;
            loop {
                let nd = unsafe { *cnodes.get_unchecked(n) };
                if nd.left < 0 {
                    unsafe { *votes_buf.get_unchecked_mut((!nd.left) as usize) += 1 };
                    break;
                }
                let col = nd.feat();
                let val = if col >= 0 && (col as usize) < rlen {
                    unsafe { *row_slice.get_unchecked(col as usize) }
                } else {
                    f32::NAN
                };
                n = if val <= nd.thresh { nd.left as usize } else { nd.right() };
            }
        }
        let mut best_idx = 0usize;
        let mut best_votes = votes_buf[0];
        for c in 1..n_classes {
            if votes_buf[c] > best_votes {
                best_votes = votes_buf[c];
                best_idx = c;
            }
        }
        unsafe { *self.class_labels.get_unchecked(best_idx) }
    }

    /// Evaluate one cell's measurement slice against this forest with exact OpenCV 4.11.0 parity
    /// (including `f32::MAX` substitution, NaN -> right, lowest-index tie-breaking, and exact
    /// majority early-exit for binary 2-class forests).
    #[inline(always)]
    pub fn eval_flat_row(&self, row_slice: &[f32], cmap: &[i32], votes_buf: &mut [u32]) -> i32 {
        let nodes = &self.nodes;
        let roots = &self.roots;
        let n_trees = roots.len();
        let n_classes = self.n_classes;
        let missing_subst = self.missing_subst.as_deref();
        let row_len = row_slice.len();
        let prebaked = self.prebaked_single_schema;

        #[inline(always)]
        fn step_node(
            node: FlatNode,
            n: usize,
            row_slice: &[f32],
            row_len: usize,
            cmap: &[i32],
            prebaked: bool,
            missing_subst: Option<&[f32]>,
        ) -> usize {
            let col = if prebaked {
                node.feat
            } else {
                unsafe { *cmap.get_unchecked(node.feat as usize) }
            };
            let mut val = if col >= 0 && (col as usize) < row_len {
                unsafe { *row_slice.get_unchecked(col as usize) }
            } else {
                f32::NAN
            };
            if val == f32::MAX {
                if let Some(msub) = missing_subst {
                    val = unsafe { *msub.get_unchecked(n) };
                    if val <= node.thresh {
                        node.left as usize
                    } else {
                        node.right as usize
                    }
                } else {
                    node.missing_child as usize
                }
            } else if val <= node.thresh {
                node.left as usize
            } else {
                node.right as usize
            }
        }

        if n_trees == 1 {
            let mut n = roots[0];
            loop {
                let node = unsafe { *nodes.get_unchecked(n) };
                if node.left < 0 {
                    return unsafe { *self.class_labels.get_unchecked(node.class_idx as usize) };
                }
                n = step_node(node, n, row_slice, row_len, cmap, prebaked, missing_subst);
            }
        }

        // Exact majority early-exit for binary 2-class forests (lowest class_idx wins ties):
        // class 0 wins iff v0 * 2 >= n_trees; class 1 wins iff v1 * 2 > n_trees.
        if n_classes == 2 {
            let need0 = n_trees.div_ceil(2) as u32;
            let need1 = (n_trees / 2 + 1) as u32;
            let mut v0 = 0u32;
            let mut v1 = 0u32;
            for &root in roots {
                let mut n = root;
                loop {
                    let node = unsafe { *nodes.get_unchecked(n) };
                    if node.left < 0 {
                        if node.class_idx == 0 {
                            v0 += 1;
                            if v0 >= need0 {
                                return self.class_labels[0];
                            }
                        } else {
                            v1 += 1;
                            if v1 >= need1 {
                                return self.class_labels[1];
                            }
                        }
                        break;
                    }
                    n = step_node(node, n, row_slice, row_len, cmap, prebaked, missing_subst);
                }
            }
            return if v0 >= v1 {
                self.class_labels[0]
            } else {
                self.class_labels[1]
            };
        }

        votes_buf[..n_classes].fill(0);
        for &root in roots {
            let mut n = root;
            loop {
                let node = unsafe { *nodes.get_unchecked(n) };
                if node.left < 0 {
                    unsafe {
                        *votes_buf.get_unchecked_mut(node.class_idx as usize) += 1;
                    }
                    break;
                }
                n = step_node(node, n, row_slice, row_len, cmap, prebaked, missing_subst);
            }
        }

        let mut best_idx = 0usize;
        let mut best_votes = votes_buf[0];
        for c in 1..n_classes {
            let v = votes_buf[c];
            if v > best_votes {
                best_votes = v;
                best_idx = c;
            }
        }
        unsafe { *self.class_labels.get_unchecked(best_idx) }
    }
}

/// Safe Rust wrapper around `qupath_classify_rtrees_flat` for direct evaluation over mmap'd
/// `.qprust` measurement buffers.
#[allow(clippy::too_many_arguments)]
pub fn eval_rtrees_flat(
    meas: &[f32],
    row_offsets: &[i32],
    row_counts: &[i32],
    row_schema_ids: Option<&[i32]>,
    n_schemas: usize,
    n_active: usize,
    col_maps: &[i32],
    tree_roots: &[i32],
    node_feat: &[i32],
    node_thresh: &[f32],
    node_left: &[i32],
    node_right: &[i32],
    node_missing_child: &[i32],
    node_class_idx: &[i32],
    node_missing_subst: Option<&[f32]>,
    class_labels: &[i32],
) -> Result<Vec<i32>, i32> {
    crate::init_rayon_once();
    let n_rows = row_offsets.len();
    if row_counts.len() != n_rows {
        return Err(-1);
    }
    if let Some(sids) = row_schema_ids {
        if sids.len() != n_rows {
            return Err(-1);
        }
    }
    if col_maps.len() < n_schemas.saturating_mul(n_active) {
        return Err(-2);
    }
    let n_nodes = node_feat.len();
    if node_thresh.len() != n_nodes
        || node_left.len() != n_nodes
        || node_right.len() != n_nodes
        || node_missing_child.len() != n_nodes
        || node_class_idx.len() != n_nodes
    {
        return Err(-2);
    }
    if let Some(ms) = node_missing_subst {
        if ms.len() != n_nodes {
            return Err(-2);
        }
    }
    let mut out_labels = vec![-1i32; n_rows];
    let rc = unsafe {
        qupath_classify_rtrees_flat(
            n_rows,
            if meas.is_empty() { std::ptr::null() } else { meas.as_ptr() },
            meas.len(),
            row_offsets.as_ptr(),
            row_counts.as_ptr(),
            row_schema_ids.map_or(std::ptr::null(), |s| s.as_ptr()),
            n_schemas,
            n_active,
            if col_maps.is_empty() { std::ptr::null() } else { col_maps.as_ptr() },
            tree_roots.len(),
            tree_roots.as_ptr(),
            n_nodes,
            node_feat.as_ptr(),
            node_thresh.as_ptr(),
            node_left.as_ptr(),
            node_right.as_ptr(),
            node_missing_child.as_ptr(),
            node_class_idx.as_ptr(),
            node_missing_subst.map_or(std::ptr::null(), |s| s.as_ptr()),
            class_labels.len(),
            class_labels.as_ptr(),
            out_labels.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc == 0 {
        Ok(out_labels)
    } else {
        Err(rc)
    }
}

/// Evaluate a compiled RTrees/DTrees forest directly over a zero-copy mmap'd `f32` measurement buffer.
///
/// Rows with `row_offsets[i] < 0` are skipped (`out_labels[i] = -1`, `out_probs[i] = NaN`).
/// When `n_schemas == 1`, `row_schema_ids_ptr` may be NULL.
/// When `out_probs_ptr` is non-NULL, stores `(best_votes as f64 / n_trees as f64) as f32`.
/// Returns `0` on success or a negative error code on invalid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_classify_rtrees_flat(
    n_rows: usize,
    meas_base_ptr: *const f32,
    meas_total_floats: usize,
    row_offsets_ptr: *const i32,
    row_counts_ptr: *const i32,
    row_schema_ids_ptr: *const i32,
    n_schemas: usize,
    n_active: usize,
    col_maps_ptr: *const i32,
    n_trees: usize,
    tree_roots_ptr: *const i32,
    n_nodes: usize,
    node_feat_ptr: *const i32,
    node_thresh_ptr: *const f32,
    node_left_ptr: *const i32,
    node_right_ptr: *const i32,
    node_missing_child_ptr: *const i32,
    node_class_idx_ptr: *const i32,
    node_missing_subst_ptr: *const f32,
    n_classes: usize,
    class_labels_ptr: *const i32,
    out_labels_ptr: *mut i32,
    out_probs_ptr: *mut f32,
) -> i32 {
    if n_rows == 0 {
        return 0;
    }
    if row_offsets_ptr.is_null()
        || row_counts_ptr.is_null()
        || out_labels_ptr.is_null()
        || n_schemas == 0
    {
        return -1;
    }
    if n_active > 0 && col_maps_ptr.is_null() {
        return -2;
    }
    if n_schemas > 1 && row_schema_ids_ptr.is_null() {
        return -2;
    }
    if meas_total_floats > 0 && meas_base_ptr.is_null() {
        return -2;
    }

    let forest = match unsafe {
        build_forest_view(
            n_trees,
            tree_roots_ptr,
            n_nodes,
            node_feat_ptr,
            node_thresh_ptr,
            node_left_ptr,
            node_right_ptr,
            node_missing_child_ptr,
            node_class_idx_ptr,
            node_missing_subst_ptr,
            n_classes,
            class_labels_ptr,
            n_active,
        )
    } {
        Ok(f) => f,
        Err(rc) => return rc,
    };

    let meas: &[f32] = if meas_total_floats == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(meas_base_ptr, meas_total_floats) }
    };
    let row_offsets = unsafe { std::slice::from_raw_parts(row_offsets_ptr, n_rows) };
    let row_counts = unsafe { std::slice::from_raw_parts(row_counts_ptr, n_rows) };
    let row_schema_ids: &[i32] = if row_schema_ids_ptr.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(row_schema_ids_ptr, n_rows) }
    };
    let col_maps: &[i32] = if n_active == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(col_maps_ptr, n_schemas * n_active) }
    };
    let out_labels = unsafe { std::slice::from_raw_parts_mut(out_labels_ptr, n_rows) };
    let n_trees_f64 = forest.roots.len() as f64;

    let eval_chunk = |base: usize, labels_chunk: &mut [i32], mut probs_chunk: Option<&mut [f32]>| {
        let mut stack_votes = [0u32; STACK_MAX_CLASSES];
        let mut heap_votes: Vec<u32> = if n_classes > STACK_MAX_CLASSES {
            vec![0u32; n_classes]
        } else {
            Vec::new()
        };
        let votes_buf: &mut [u32] = if n_classes <= STACK_MAX_CLASSES {
            &mut stack_votes[..n_classes]
        } else {
            &mut heap_votes[..]
        };

        let len = labels_chunk.len();
        for j in 0..len {
            let i = base + j;
            let off = row_offsets[i];
            if off < 0 {
                labels_chunk[j] = -1;
                if let Some(ref mut probs) = probs_chunk {
                    probs[j] = f32::NAN;
                }
                continue;
            }
            let sid = if row_schema_ids.is_empty() {
                0usize
            } else {
                let s = row_schema_ids[i];
                if s < 0 || (s as usize) >= n_schemas {
                    labels_chunk[j] = -1;
                    if let Some(ref mut probs) = probs_chunk {
                        probs[j] = f32::NAN;
                    }
                    continue;
                }
                s as usize
            };
            let off_u = off as usize;
            let cnt = row_counts[i].max(0) as usize;
            let end_u = off_u.saturating_add(cnt).min(meas_total_floats);
            let row_slice = if off_u <= end_u {
                &meas[off_u..end_u]
            } else {
                &[]
            };
            let cmap = if n_active == 0 {
                &[]
            } else {
                &col_maps[sid * n_active..(sid + 1) * n_active]
            };

            let (label, best_votes) = eval_row(
                &forest,
                |f| {
                    let col = unsafe { *cmap.get_unchecked(f) };
                    if col >= 0 && (col as usize) < row_slice.len() {
                        unsafe { *row_slice.get_unchecked(col as usize) }
                    } else {
                        f32::NAN
                    }
                },
                votes_buf,
                false,
            );
            labels_chunk[j] = label;
            if let Some(ref mut probs) = probs_chunk {
                probs[j] = (best_votes as f64 / n_trees_f64) as f32;
            }
        }
    };

    if out_probs_ptr.is_null() {
        if n_rows >= PARALLEL_ROW_THRESHOLD {
            out_labels
                .par_chunks_mut(PARALLEL_CHUNK_ROWS)
                .enumerate()
                .for_each(|(cidx, chunk)| {
                    eval_chunk(cidx * PARALLEL_CHUNK_ROWS, chunk, None);
                });
        } else {
            eval_chunk(0, out_labels, None);
        }
    } else {
        let out_probs = unsafe { std::slice::from_raw_parts_mut(out_probs_ptr, n_rows) };
        if n_rows >= PARALLEL_ROW_THRESHOLD {
            out_labels
                .par_chunks_mut(PARALLEL_CHUNK_ROWS)
                .zip(out_probs.par_chunks_mut(PARALLEL_CHUNK_ROWS))
                .enumerate()
                .for_each(|(cidx, (l_chunk, p_chunk))| {
                    eval_chunk(cidx * PARALLEL_CHUNK_ROWS, l_chunk, Some(p_chunk));
                });
        } else {
            eval_chunk(0, out_labels, Some(out_probs));
        }
    }

    0
}

/// Evaluate a compiled RTrees/DTrees forest over a contiguous row-major `n_rows × n_cols` `f32` matrix.
///
/// - `out_labels_ptr`: required, length `n_rows`.
/// - `out_win_probs_ptr`: optional (may be NULL), length `n_rows` (winning class vote proportion).
/// - `out_all_probs_ptr`: optional (may be NULL), length `n_rows * n_classes` (per-class vote proportions,
///   written at column `class_labels[c]`; requires all `class_labels` in `0..n_classes`).
/// Returns `0` on success or a negative error code on invalid arguments.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_classify_rtrees_dense(
    n_rows: usize,
    n_cols: usize,
    samples_ptr: *const f32,
    n_trees: usize,
    tree_roots_ptr: *const i32,
    n_nodes: usize,
    node_feat_ptr: *const i32,
    node_thresh_ptr: *const f32,
    node_left_ptr: *const i32,
    node_right_ptr: *const i32,
    node_missing_child_ptr: *const i32,
    node_class_idx_ptr: *const i32,
    node_missing_subst_ptr: *const f32,
    n_classes: usize,
    class_labels_ptr: *const i32,
    out_labels_ptr: *mut i32,
    out_win_probs_ptr: *mut f32,
    out_all_probs_ptr: *mut f32,
) -> i32 {
    if n_rows == 0 {
        return 0;
    }
    if out_labels_ptr.is_null() {
        return -1;
    }
    if n_cols > 0 && samples_ptr.is_null() {
        return -2;
    }

    let forest = match unsafe {
        build_forest_view(
            n_trees,
            tree_roots_ptr,
            n_nodes,
            node_feat_ptr,
            node_thresh_ptr,
            node_left_ptr,
            node_right_ptr,
            node_missing_child_ptr,
            node_class_idx_ptr,
            node_missing_subst_ptr,
            n_classes,
            class_labels_ptr,
            n_cols,
        )
    } {
        Ok(f) => f,
        Err(rc) => return rc,
    };

    let want_all_probs = !out_all_probs_ptr.is_null();
    if want_all_probs {
        for &lbl in forest.class_labels {
            if lbl < 0 || (lbl as usize) >= n_classes {
                return -6;
            }
        }
    }

    let total_samples = match n_rows.checked_mul(n_cols) {
        Some(v) => v,
        None => return -7,
    };
    let samples: &[f32] = if total_samples == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(samples_ptr, total_samples) }
    };
    let out_labels = unsafe { std::slice::from_raw_parts_mut(out_labels_ptr, n_rows) };
    let n_trees_f64 = forest.roots.len() as f64;

    let eval_chunk = |base: usize,
                      labels_chunk: &mut [i32],
                      mut win_probs_chunk: Option<&mut [f32]>,
                      mut all_probs_chunk: Option<&mut [f32]>| {
        let mut stack_votes = [0u32; STACK_MAX_CLASSES];
        let mut heap_votes: Vec<u32> = if n_classes > STACK_MAX_CLASSES {
            vec![0u32; n_classes]
        } else {
            Vec::new()
        };
        let votes_buf: &mut [u32] = if n_classes <= STACK_MAX_CLASSES {
            &mut stack_votes[..n_classes]
        } else {
            &mut heap_votes[..]
        };

        let fill_all = all_probs_chunk.is_some();
        let len = labels_chunk.len();
        for j in 0..len {
            let i = base + j;
            let row = if n_cols == 0 {
                &[]
            } else {
                &samples[i * n_cols..(i + 1) * n_cols]
            };
            let (label, best_votes) = eval_row(
                &forest,
                |f| unsafe { *row.get_unchecked(f) },
                votes_buf,
                fill_all,
            );
            labels_chunk[j] = label;
            if let Some(ref mut wp) = win_probs_chunk {
                wp[j] = (best_votes as f64 / n_trees_f64) as f32;
            }
            if let Some(ref mut ap) = all_probs_chunk {
                let dst = &mut ap[j * n_classes..(j + 1) * n_classes];
                for c in 0..n_classes {
                    let col = forest.class_labels[c] as usize;
                    dst[col] = (votes_buf[c] as f64 / n_trees_f64) as f32;
                }
            }
        }
    };

    match (out_win_probs_ptr.is_null(), out_all_probs_ptr.is_null()) {
        (true, true) => {
            if n_rows >= PARALLEL_ROW_THRESHOLD {
                out_labels
                    .par_chunks_mut(PARALLEL_CHUNK_ROWS)
                    .enumerate()
                    .for_each(|(cidx, chunk)| {
                        eval_chunk(cidx * PARALLEL_CHUNK_ROWS, chunk, None, None);
                    });
            } else {
                eval_chunk(0, out_labels, None, None);
            }
        }
        (false, true) => {
            let out_win = unsafe { std::slice::from_raw_parts_mut(out_win_probs_ptr, n_rows) };
            if n_rows >= PARALLEL_ROW_THRESHOLD {
                out_labels
                    .par_chunks_mut(PARALLEL_CHUNK_ROWS)
                    .zip(out_win.par_chunks_mut(PARALLEL_CHUNK_ROWS))
                    .enumerate()
                    .for_each(|(cidx, (l_chunk, wp_chunk))| {
                        eval_chunk(cidx * PARALLEL_CHUNK_ROWS, l_chunk, Some(wp_chunk), None);
                    });
            } else {
                eval_chunk(0, out_labels, Some(out_win), None);
            }
        }
        (true, false) => {
            let out_all =
                unsafe { std::slice::from_raw_parts_mut(out_all_probs_ptr, n_rows * n_classes) };
            let ap_chunk_len = PARALLEL_CHUNK_ROWS * n_classes;
            if n_rows >= PARALLEL_ROW_THRESHOLD {
                out_labels
                    .par_chunks_mut(PARALLEL_CHUNK_ROWS)
                    .zip(out_all.par_chunks_mut(ap_chunk_len))
                    .enumerate()
                    .for_each(|(cidx, (l_chunk, ap_chunk))| {
                        eval_chunk(cidx * PARALLEL_CHUNK_ROWS, l_chunk, None, Some(ap_chunk));
                    });
            } else {
                eval_chunk(0, out_labels, None, Some(out_all));
            }
        }
        (false, false) => {
            let out_win = unsafe { std::slice::from_raw_parts_mut(out_win_probs_ptr, n_rows) };
            let out_all =
                unsafe { std::slice::from_raw_parts_mut(out_all_probs_ptr, n_rows * n_classes) };
            let ap_chunk_len = PARALLEL_CHUNK_ROWS * n_classes;
            if n_rows >= PARALLEL_ROW_THRESHOLD {
                out_labels
                    .par_chunks_mut(PARALLEL_CHUNK_ROWS)
                    .zip(out_win.par_chunks_mut(PARALLEL_CHUNK_ROWS))
                    .zip(out_all.par_chunks_mut(ap_chunk_len))
                    .enumerate()
                    .for_each(|(cidx, ((l_chunk, wp_chunk), ap_chunk))| {
                        eval_chunk(
                            cidx * PARALLEL_CHUNK_ROWS,
                            l_chunk,
                            Some(wp_chunk),
                            Some(ap_chunk),
                        );
                    });
            } else {
                eval_chunk(0, out_labels, Some(out_win), Some(out_all));
            }
        }
    }

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dense_nan_fltmax_and_tiebreak() {
        // Two 1-split trees:
        // Tree 0 (root 0): feat 0 <= 5.0 -> leaf 1 (classIdx 0, label 10) else leaf 2 (classIdx 1, label 20); missing_child = 1
        // Tree 1 (root 3): feat 1 <= 5.0 -> leaf 4 (classIdx 1, label 20) else leaf 5 (classIdx 0, label 10); missing_child = 5
        let roots = [0i32, 3i32];
        let feat = [0, -1, -1, 1, -1, -1];
        let thresh = [5.0f32, 0.0, 0.0, 5.0, 0.0, 0.0];
        let left = [1, -1, -1, 4, -1, -1];
        let right = [2, -1, -1, 5, -1, -1];
        let missing = [1, -1, -1, 5, -1, -1];
        let class_idx = [0, 0, 1, 0, 1, 0];
        let labels = [10i32, 20i32];

        // Row 0: [1.0, 1.0] -> Tree0: classIdx 0, Tree1: classIdx 1 -> 1-1 tie -> lowest idx (0) -> label 10, prob 0.5
        // Row 1: [NaN, 1.0] -> Tree0: NaN goes right (classIdx 1), Tree1: classIdx 1 -> label 20, prob 1.0
        // Row 2: [FLT_MAX, FLT_MAX] -> Tree0: missing->1 (classIdx 0), Tree1: missing->5 (classIdx 0) -> label 10, prob 1.0
        // Row 3: [10.0, NaN] -> Tree0: right (classIdx 1), Tree1: NaN goes right (classIdx 0) -> 1-1 tie -> label 10, prob 0.5
        let samples = [
            1.0f32, 1.0,
            f32::NAN, 1.0,
            f32::MAX, f32::MAX,
            10.0, f32::NAN,
        ];
        let mut out_labels = [0i32; 4];
        let mut out_probs = [0.0f32; 4];

        let rc = unsafe {
            qupath_classify_rtrees_dense(
                4,
                2,
                samples.as_ptr(),
                roots.len(),
                roots.as_ptr(),
                feat.len(),
                feat.as_ptr(),
                thresh.as_ptr(),
                left.as_ptr(),
                right.as_ptr(),
                missing.as_ptr(),
                class_idx.as_ptr(),
                std::ptr::null(),
                labels.len(),
                labels.as_ptr(),
                out_labels.as_mut_ptr(),
                out_probs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(out_labels, [10, 20, 10, 10]);
        assert_eq!(out_probs, [0.5, 1.0, 1.0, 0.5]);
    }

    #[test]
    fn test_flat_mmap_multi_schema_and_parallel() {
        // Single tree: feat 0 <= 10.0 -> class 0 else class 1; missing_child = 1
        let roots = [0i32];
        let feat = [0, -1, -1];
        let thresh = [10.0f32, 0.0, 0.0];
        let left = [1, -1, -1];
        let right = [2, -1, -1];
        let missing = [1, -1, -1];
        let class_idx = [0, 0, 1];
        let labels = [0i32, 1i32];

        // 2 schemas: schema 0 maps feat0 -> col 1; schema 1 maps feat0 -> col 0
        let n_rows = 2500usize;
        let mut meas = Vec::with_capacity(n_rows * 2);
        let mut row_offsets = Vec::with_capacity(n_rows);
        let mut row_counts = Vec::with_capacity(n_rows);
        let mut row_schemas = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let s = (i % 2) as i32;
            row_schemas.push(s);
            row_offsets.push(if i == 13 { -1 } else { (i * 2) as i32 });
            row_counts.push(2);
            let v = if i % 3 == 0 { 25.0f32 } else { 2.0f32 };
            if s == 0 {
                meas.push(0.0);
                meas.push(v);
            } else {
                meas.push(v);
                meas.push(0.0);
            }
        }
        let col_maps = [1i32, 0i32];
        let mut out_labels = vec![-99i32; n_rows];
        let mut out_probs = vec![0.0f32; n_rows];

        let rc = unsafe {
            qupath_classify_rtrees_flat(
                n_rows,
                meas.as_ptr(),
                meas.len(),
                row_offsets.as_ptr(),
                row_counts.as_ptr(),
                row_schemas.as_ptr(),
                2,
                1,
                col_maps.as_ptr(),
                roots.len(),
                roots.as_ptr(),
                feat.len(),
                feat.as_ptr(),
                thresh.as_ptr(),
                left.as_ptr(),
                right.as_ptr(),
                missing.as_ptr(),
                class_idx.as_ptr(),
                std::ptr::null(),
                labels.len(),
                labels.as_ptr(),
                out_labels.as_mut_ptr(),
                out_probs.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        for i in 0..n_rows {
            if i == 13 {
                assert_eq!(out_labels[i], -1);
                assert!(out_probs[i].is_nan());
            } else {
                let expected = if i % 3 == 0 { 1 } else { 0 };
                assert_eq!(out_labels[i], expected, "mismatch at row {i}");
                assert_eq!(out_probs[i], 1.0);
            }
        }
    }

    #[test]
    fn test_prepared_forest_binary_early_exit_and_tiebreak_parity() {
        // 4-tree binary forest (even count tests exact 2-2 tie -> class 0 wins!):
        // Tree 0: feat0 <= 1.0 -> c0 else c1
        // Tree 1: feat0 <= 2.0 -> c0 else c1
        // Tree 2: feat0 <= 3.0 -> c0 else c1
        // Tree 3: feat0 <= 4.0 -> c0 else c1
        let roots = [0i32, 3, 6, 9];
        let feat = [0, -1, -1, 0, -1, -1, 0, -1, -1, 0, -1, -1];
        let thresh = [1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0, 0.0, 0.0];
        let left = [1, -1, -1, 4, -1, -1, 7, -1, -1, 10, -1, -1];
        let right = [2, -1, -1, 5, -1, -1, 8, -1, -1, 11, -1, -1];
        let missing = [1, -1, -1, 5, -1, -1, 7, -1, -1, 11, -1, -1]; // 2 votes c0, 2 votes c1 -> tie -> c0
        let class_idx = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
        let labels = [10i32, 20i32];

        let col_maps = [1i32];
        let prep_single = PreparedForest::new(
            1, &roots, &feat, &thresh, &left, &right, &missing, &class_idx, None, &labels, Some(&col_maps),
        )
        .unwrap();
        let prep_multi = PreparedForest::new(
            1, &roots, &feat, &thresh, &left, &right, &missing, &class_idx, None, &labels, None,
        )
        .unwrap();

        let samples = [0.5f32, 1.5, 2.5, 3.5, 4.5, f32::NAN, f32::MAX];
        let mut meas = Vec::new();
        let mut offs = Vec::new();
        let mut cnts = Vec::new();
        for (i, &v) in samples.iter().enumerate() {
            offs.push((i * 2) as i32);
            cnts.push(2);
            meas.push(0.0);
            meas.push(v);
        }
        let expected = eval_rtrees_flat(
            &meas, &offs, &cnts, None, 1, 1, &col_maps, &roots, &feat, &thresh, &left, &right,
            &missing, &class_idx, None, &labels,
        )
        .unwrap();
        let mut votes = [0u32; 2];
        for (i, &exp) in expected.iter().enumerate() {
            let row = &meas[i * 2..i * 2 + 2];
            assert_eq!(prep_single.eval_flat_row(row, &col_maps, &mut votes), exp, "single mismatch at {i}");
            assert_eq!(prep_multi.eval_flat_row(row, &col_maps, &mut votes), exp, "multi mismatch at {i}");
        }
        // Check exact tie-break (2.5 -> 2 votes c0, 2 votes c1 -> 10; 3.5 -> 1 vote c0, 3 votes c1 -> 20)
        assert_eq!(expected, [10, 10, 10, 20, 20, 20, 10]);

        // Also test compact 12-byte 4-wide ILP batch evaluator (`missing_child == right` for all nodes)
        let missing_right = [2, -1, -1, 5, -1, -1, 8, -1, -1, 11, -1, -1];
        let prep_compact = PreparedForest::new(
            1, &roots, &feat, &thresh, &left, &right, &missing_right, &class_idx, None, &labels, Some(&col_maps),
        )
        .unwrap();
        assert!(prep_compact.compact_nodes.is_some());
        let expected_r = eval_rtrees_flat(
            &meas, &offs, &cnts, None, 1, 1, &col_maps, &roots, &feat, &thresh, &left, &right,
            &missing_right, &class_idx, None, &labels,
        )
        .unwrap();
        let row_slices: Vec<&[f32]> = (0..samples.len()).map(|i| &meas[i * 2..i * 2 + 2]).collect();
        let cmaps_vec: Vec<&[i32]> = vec![&col_maps[..]; samples.len()];
        let mut batch_out = vec![-1i32; samples.len()];
        prep_compact.eval_flat_batch(&row_slices, &cmaps_vec, &mut batch_out, &mut votes);
        assert_eq!(batch_out, expected_r, "4-wide compact ILP batch must match eval_rtrees_flat bit-for-bit");
    }
}
