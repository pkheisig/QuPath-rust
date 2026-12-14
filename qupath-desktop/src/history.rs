// SPDX-License-Identifier: GPL-3.0-or-later
//! Annotation history lives with the full-resolution geometry, never with the
//! decimated display paths. Each edit holds just the affected objects.
use crate::slides::{LiveAnnotation, LiveSlideState};
use std::collections::VecDeque;

const MAX_EDITS: usize = 64;
const MAX_BYTES: usize = 32 * 1024 * 1024;

pub(crate) enum Edit {
    Remove(usize),
    Insert(usize, LiveAnnotation),
    Restore(Vec<(usize, LiveAnnotation)>),
}

impl Edit {
    fn apply(self, annotations: &mut Vec<LiveAnnotation>) -> Self {
        match self {
            Self::Remove(i) => Self::Insert(i, annotations.remove(i)),
            Self::Insert(i, ann) => {
                annotations.insert(i, ann);
                Self::Remove(i)
            }
            Self::Restore(mut changes) => {
                for (i, old) in &mut changes {
                    std::mem::swap(&mut annotations[*i], old);
                }
                Self::Restore(changes)
            }
        }
    }

    fn bytes(&self) -> usize {
        fn size(a: &LiveAnnotation) -> usize {
            std::mem::size_of_val(a)
                + a.id.len()
                + a.raw_wkb.as_ref().map_or(0, Vec::len)
                + a.name.as_ref().map_or(0, String::len)
                + a.class_name.as_ref().map_or(0, String::len)
                + a.rings
                    .iter()
                    .map(|r| std::mem::size_of_val(r) + std::mem::size_of_val(&r[..]))
                    .sum::<usize>()
                + a.measurements
                    .iter()
                    .map(|m| std::mem::size_of_val(m) + m.0.len())
                    .sum::<usize>()
        }
        match self {
            Self::Remove(_) => 0,
            Self::Insert(_, ann) => size(ann),
            Self::Restore(items) => items.iter().map(|(_, ann)| size(ann)).sum(),
        }
    }
}

#[derive(Default)]
struct Stack {
    entries: VecDeque<(Edit, usize)>,
    bytes: usize,
}

impl Stack {
    fn push(&mut self, edit: Edit) {
        let bytes = edit.bytes();
        self.entries.push_back((edit, bytes));
        self.bytes += bytes;
        while self.entries.len() > MAX_EDITS || self.bytes > MAX_BYTES {
            let (_, removed) = self.entries.pop_front().unwrap();
            self.bytes -= removed;
        }
    }

    fn pop(&mut self) -> Option<Edit> {
        let (edit, size) = self.entries.pop_back()?;
        self.bytes -= size;
        Some(edit)
    }
}

#[derive(Default)]
pub(crate) struct History {
    undo: Stack,
    redo: Stack,
}

impl History {
    pub fn record(&mut self, edit: Edit) {
        self.undo.push(edit);
        self.redo = Stack::default();
    }
    pub fn available(&self) -> (bool, bool) {
        (!self.undo.entries.is_empty(), !self.redo.entries.is_empty())
    }
}

impl LiveSlideState {
    pub fn append_annotation(&mut self, ann: LiveAnnotation) {
        self.history.record(Edit::Remove(self.annotations.len()));
        self.annotations.push(ann);
        self.changed_annotations();
    }

    pub fn changed_annotations(&mut self) {
        self.dirty = true;
        self.edit_gen = self.edit_gen.wrapping_add(1);
    }

    pub fn restore_annotation_edit(&mut self, redo: bool) -> bool {
        let History { undo, redo: future } = &mut self.history;
        let (src, dst) = if redo { (future, undo) } else { (undo, future) };
        let Some(edit) = src.pop() else { return false };
        dst.push(edit.apply(&mut self.annotations));
        self.changed_annotations();
        true
    }
}
