//! Entries of `/texture-cache`: the flattened layer-stack result per texture set and channel.
//! Paths are `/texture-cache/<set>/<n>` (2019) or `/texture-cache/<set>/<tile>/<n>` (2020 on), where `<n>` is
//! a single channel bit ([`crate::model::ProjectChannel::from_bit`] names them). In projects saved in the document's
//! compact layout `<n>` is the channel's index in the mask instead, so the same name means another channel.

use super::layout::Layout;
use super::paths;
use crate::decode::document::Scalar;
use std::collections::HashMap;

/// How a project numbers its cache leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafNumbering {
    /// The channel's bit.
    Bit,
    /// The channel's index in the mask.
    Index,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheEntryRef {
    pub path: String,
    /// Texture set id.
    pub set: String,
    /// Middle level added in 2020; the same constant in every file seen so far.
    pub tile: Option<String>,
    /// Channel bit, e.g. 1 = base colour, 2 = height.
    pub channel_bit: u64,
    pub len: u64,
}

impl CacheEntryRef {
    /// Numeric leaf datasets below `/texture-cache`; `header` and `list` are skipped.
    pub fn all_in(layout: &Layout, numbering: LeafNumbering) -> Vec<CacheEntryRef> {
        layout.datasets_under(paths::TEXTURE_CACHE).filter_map(|d| Self::from_path(d.path, d.len, numbering)).collect()
    }

    /// The entries whose folder's `list` names them. A project saved by a version numbering leaves by index keeps the
    /// leaves an older version named by bit next to them, and `2` or `64` is a channel in both; `list` names the
    /// leaves in use. `read` gives a dataset's bytes; a folder without a readable list keeps every entry.
    pub(super) fn in_use(entries: Vec<CacheEntryRef>, read: impl Fn(&str) -> Option<Vec<u8>>) -> Vec<CacheEntryRef> {
        let mut lists: HashMap<String, Option<Vec<u64>>> = HashMap::new();
        entries
            .into_iter()
            .filter(|e| {
                let Some((folder, leaf)) = e.path.rsplit_once('/') else { return true };
                let list = lists.entry(folder.to_string()).or_insert_with(|| read(&format!("{folder}/list")).and_then(|d| parse_leaf_list(&d)));
                list.as_ref().is_none_or(|l| leaf.parse().is_ok_and(|n: u64| l.contains(&n)))
            })
            .collect()
    }

    fn from_path(path: &str, len: u64, numbering: LeafNumbering) -> Option<CacheEntryRef> {
        let rest = path.strip_prefix(paths::TEXTURE_CACHE)?.strip_prefix('/')?;
        let parts: Vec<&str> = rest.split('/').collect();
        let (set, tile, leaf) = match parts.as_slice() {
            [set, leaf] => (set, None, leaf),
            [set, tile, leaf] => (set, Some(tile.to_string()), leaf),
            _ => return None,
        };
        let leaf: u64 = leaf.parse().ok()?;
        let channel_bit = match numbering {
            LeafNumbering::Bit => leaf,
            LeafNumbering::Index => Scalar::Enum(leaf).channel_bit()?,
        };
        Some(CacheEntryRef { path: path.to_string(), set: set.to_string(), tile, channel_bit, len })
    }
}

/// The leaves a cache folder's `list` names, as projects numbering them by index store it: 16-byte big-endian
/// indices, nothing else. `None` when the bytes are not that.
fn parse_leaf_list(data: &[u8]) -> Option<Vec<u64>> {
    let (entries, rest) = data.as_chunks::<16>();
    if entries.is_empty() || !rest.is_empty() {
        return None;
    }
    entries.iter().map(|e| u64::try_from(u128::from_be_bytes(*e)).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_numeric_leaves_count() {
        assert_eq!(CacheEntryRef::from_path("/texture-cache/7/38/128", 4, LeafNumbering::Bit).map(|e| e.channel_bit), Some(128));
        assert_eq!(CacheEntryRef::from_path("/texture-cache/7/2", 4, LeafNumbering::Bit).map(|e| e.tile), Some(None));
        assert!(CacheEntryRef::from_path("/texture-cache/7/38/list", 4, LeafNumbering::Bit).is_none());
        assert!(CacheEntryRef::from_path("/texture-cache/header", 4, LeafNumbering::Bit).is_none());
    }

    #[test]
    fn compact_projects_number_leaves_by_index() {
        let bit = |path| CacheEntryRef::from_path(path, 4, LeafNumbering::Index).map(|e| e.channel_bit);
        assert_eq!(bit("/texture-cache/7/38/7"), Some(128));
        assert_eq!(bit("/texture-cache/7/38/0"), Some(1));
        assert_eq!(bit("/texture-cache/7/38/64"), Some(1 << 14));
        assert_eq!(bit("/texture-cache/7/38/1000"), None);
    }

    #[test]
    fn leaves_an_older_version_left_behind_are_not_read() {
        // bits 2 (height), 64 (glossiness) and 128 (roughness) next to indices 0, 1 and 64 (base colour, height, user 0)
        let entries: Vec<_> = ["0", "1", "2", "64", "128"]
            .iter()
            .filter_map(|leaf| CacheEntryRef::from_path(&format!("/texture-cache/7/38/{leaf}"), 4, LeafNumbering::Index))
            .collect();
        let list: Vec<u8> = [0u128, 1, 64].iter().flat_map(|n| n.to_be_bytes()).collect();
        let used = CacheEntryRef::in_use(entries.clone(), |path| (path == "/texture-cache/7/38/list").then(|| list.clone()));
        assert_eq!(used.iter().map(|e| e.channel_bit).collect::<Vec<_>>(), [1, 2, 1 << 14]);
        // no list, or one that is not whole: every leaf with a channel stays
        assert_eq!(CacheEntryRef::in_use(entries.clone(), |_| None).len(), 4);
        assert_eq!(CacheEntryRef::in_use(entries, |_| Some(vec![0; 20])).len(), 4);
    }
}
