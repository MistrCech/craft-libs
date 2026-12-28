//! An image resource that holds one image per UV tile (Verified, document format 80): the record under
//! `/resources/<id>` is no image but a list of the tiles' own image resources.
//!
//! The bytes `.S4TID..`, then a Qt data stream: u32 version (1 seen), u64 tile count, then per tile its indices (i32
//! column, i32 row; [0, 0] is UV 0..1) and the name of its dataset under `/resources` as a byte array. Nothing follows.

use super::DecodeError;
use crate::container::qds::QDataStream;

const RECORD: &str = "tile images";
const MAGIC: &[u8] = b".S4TID..";
const VERSION: u32 = 1;

/// The image of one UV tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileImageRef {
    /// Column and row of the tile; [0, 0] is UV 0..1.
    pub indices: [i32; 2],
    /// The image's dataset under `/resources`.
    pub resource: String,
}

/// Whether a resource's bytes list one image per UV tile.
pub fn is_tile_list(data: &[u8]) -> bool {
    data.starts_with(MAGIC)
}

/// The tiles' images of a resource [`is_tile_list`] says holds one per UV tile.
pub fn parse(data: &[u8]) -> Result<Vec<TileImageRef>, DecodeError> {
    let body = data.strip_prefix(MAGIC).ok_or_else(|| DecodeError::invalid(RECORD, "no list of tile images"))?;
    let mut stream = QDataStream::new(body);
    let qds = DecodeError::qds;
    let version = stream.read_u32().map_err(qds(RECORD))?;
    if version != VERSION {
        return Err(DecodeError::invalid(RECORD, format!("version {version}")));
    }
    let count = (u64::from(stream.read_u32().map_err(qds(RECORD))?) << 32) | u64::from(stream.read_u32().map_err(qds(RECORD))?);
    let mut tiles = Vec::new();
    for _ in 0..count {
        let u = stream.read_u32().map_err(qds(RECORD))?.cast_signed();
        let v = stream.read_u32().map_err(qds(RECORD))?.cast_signed();
        let name = stream.read_byte_array().map_err(qds(RECORD))?;
        let resource = std::str::from_utf8(name).map_err(|_| DecodeError::invalid(RECORD, "a tile's resource name is not text"))?;
        tiles.push(TileImageRef { indices: [u, v], resource: resource.to_string() });
    }
    if !stream.is_at_end() {
        return Err(DecodeError::invalid(RECORD, format!("unexpected data after the list at offset {}", stream.position())));
    }
    Ok(tiles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::qds::test_encoder::QdsWriter as W;

    fn list(version: u32, tiles: &[([u32; 2], &str)]) -> Vec<u8> {
        let mut w = W::new();
        w.raw_u32(version).raw_u32(0).raw_u32(tiles.len() as u32);
        for ([u, v], name) in tiles {
            w.raw_u32(*u).raw_u32(*v).raw_u32(name.len() as u32).raw_bytes(name.as_bytes());
        }
        [MAGIC, &w.finish()].concat()
    }

    #[test]
    fn a_list_names_each_tiles_image() {
        let data = list(1, &[([0, 0], "aa.image"), ([1, 0], "bb.image")]);
        assert!(is_tile_list(&data) && !is_tile_list(&data[1..]));
        let tiles = parse(&data).unwrap();
        assert_eq!(tiles, [([0, 0], "aa.image"), ([1, 0], "bb.image")].map(|(indices, r)| TileImageRef { indices, resource: r.to_string() }));
        assert_eq!(parse(&list(1, &[])).unwrap(), []);
    }

    #[test]
    fn damaged_lists_are_refused() {
        let good = list(1, &[([0, 0], "aa.image")]);
        for cut in 0..good.len() {
            assert!(parse(&good[..cut]).is_err(), "cut at {cut}");
        }
        assert!(parse(&[good.as_slice(), &[0]].concat()).is_err(), "data after the list");
        assert!(parse(&list(2, &[])).is_err(), "an unknown version");
        // a count no data backs
        let mut huge = good.clone();
        huge[12..20].fill(0xff);
        assert!(parse(&huge).is_err());
    }
}
