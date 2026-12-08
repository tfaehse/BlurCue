//! Accepted ROI mask blobs: the `masks` table's read/write helpers.
//!
//! Masks are compact, frame-local bitpacked ROI blobs (see
//! `blurcue_domain::RoiMask`). They are stored with the observation that
//! renders them; every write stamps the revision that produced it.

use crate::ProjectResult;
use blurcue_domain::{MaskId, PixelRect, RevisionId, RoiMask};
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};

/// Full persisted mask row. `obs_id` is the owning observation's row id.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct MaskRow {
    pub mask_id: MaskId,
    pub obs_id: i64,
    pub bounds: PixelRect,
    pub width: u32,
    pub height: u32,
    /// Bitpacked mask. Empty in edit-log JSON when `blob` names it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data: Vec<u8>,
    pub revision: RevisionId,
    /// Edit-log only: SHA-256 of `data` in `edit_mask_blobs`. Never set on a
    /// row read from or written to the `masks` table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob: Option<String>,
}

impl MaskRow {
    pub(crate) fn to_roi(&self) -> RoiMask {
        RoiMask {
            bounds: self.bounds,
            width: self.width,
            height: self.height,
            data: self.data.clone(),
        }
    }

    pub(crate) fn from_roi(
        mask_id: MaskId,
        obs_id: i64,
        roi: &RoiMask,
        revision: RevisionId,
    ) -> ProjectResult<MaskRow> {
        if roi.bounds.is_empty() {
            return Err(crate::ProjectError::InvalidEdit(
                "mask bounds are empty".into(),
            ));
        }
        if roi.data.len() != RoiMask::stride(roi.width) as usize * roi.height as usize {
            return Err(crate::ProjectError::InvalidEdit(
                "mask data length does not match its ROI".into(),
            ));
        }
        Ok(MaskRow {
            mask_id,
            obs_id,
            bounds: roi.bounds,
            width: roi.width,
            height: roi.height,
            data: roi.data.clone(),
            revision,
            blob: None,
        })
    }
}

pub(crate) fn read_mask_row(r: &Row<'_>) -> rusqlite::Result<MaskRow> {
    Ok(MaskRow {
        mask_id: MaskId(r.get::<_, i64>(0)? as u64),
        obs_id: r.get(1)?,
        bounds: PixelRect {
            x: r.get(2)?,
            y: r.get(3)?,
            w: r.get(4)?,
            h: r.get(5)?,
        },
        width: r.get::<_, i64>(6)? as u32,
        height: r.get::<_, i64>(7)? as u32,
        data: r.get(8)?,
        revision: RevisionId(r.get::<_, i64>(9)? as u64),
        blob: None,
    })
}

pub(crate) const MASK_COLS: &str =
    "mask_id, obs_id, bounds_x, bounds_y, bounds_w, bounds_h, width, height, data, revision";

/// Inserts a mask row. The owning observation must already exist with
/// `mask_id` NULL or pointing elsewhere; linking is done by the caller via
/// `observations::set_observation_mask` (masks and observations reference
/// each other, so the link is written after both rows exist).
pub(crate) fn insert_mask(conn: &Connection, row: &MaskRow) -> ProjectResult<()> {
    conn.execute(
        &format!(
            "INSERT INTO masks ({MASK_COLS}) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)"
        ),
        params![
            row.mask_id.0 as i64,
            row.obs_id,
            row.bounds.x,
            row.bounds.y,
            row.bounds.w,
            row.bounds.h,
            row.width as i64,
            row.height as i64,
            row.data,
            row.revision.0 as i64,
        ],
    )?;
    Ok(())
}

pub(crate) fn mask_row(conn: &Connection, mask: MaskId) -> ProjectResult<Option<MaskRow>> {
    conn.query_row(
        &format!("SELECT {MASK_COLS} FROM masks WHERE mask_id = ?1"),
        params![mask.0 as i64],
        read_mask_row,
    )
    .optional()
    .map_err(Into::into)
}

pub(crate) fn delete_mask(conn: &Connection, mask: MaskId) -> ProjectResult<()> {
    conn.execute(
        "DELETE FROM masks WHERE mask_id = ?1",
        params![mask.0 as i64],
    )?;
    Ok(())
}

// ---- edit-log mask payloads -------------------------------------------------

/// Store `data` once in `edit_mask_blobs`; returns its SHA-256 key.
pub(crate) fn put_edit_blob(conn: &Connection, data: &[u8]) -> ProjectResult<String> {
    use sha2::{Digest, Sha256};
    let key = hex::encode(Sha256::digest(data));
    conn.execute(
        "INSERT OR IGNORE INTO edit_mask_blobs (sha256, data) VALUES (?1, ?2)",
        params![key, data],
    )?;
    Ok(key)
}

/// Fetch an edit-log mask payload by key.
pub(crate) fn get_edit_blob(conn: &Connection, key: &str) -> ProjectResult<Vec<u8>> {
    conn.query_row(
        "SELECT data FROM edit_mask_blobs WHERE sha256 = ?1",
        params![key],
        |r| r.get(0),
    )
    .optional()?
    .ok_or_else(|| crate::ProjectError::Corrupt(format!("edit-log mask blob {key} missing")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_row_roundtrips_through_roi() {
        let bounds = PixelRect::new(3, 5, 9, 2).unwrap();
        let stride = RoiMask::stride(9) as usize;
        let mut roi = RoiMask::new(bounds, vec![0u8; stride * 2]).unwrap();
        roi.set(8, 0, true);
        roi.set(0, 1, true);

        let row = MaskRow::from_roi(MaskId(4), 11, &roi, RevisionId(7)).expect("row");
        assert_eq!(row.mask_id, MaskId(4));
        assert_eq!(row.obs_id, 11);
        assert_eq!(row.revision, RevisionId(7));
        let back = row.to_roi();
        assert_eq!(back, roi);
        assert!(back.get(8, 0));
        assert!(back.get(0, 1));
    }

    #[test]
    fn mask_row_rejects_bad_shapes() {
        let bounds = PixelRect::new(0, 0, 9, 2).unwrap();
        let bad = RoiMask {
            bounds,
            width: 9,
            height: 2,
            data: vec![0u8; 3], // wrong length (needs stride 2 * 2)
        };
        assert!(MaskRow::from_roi(MaskId(1), 1, &bad, RevisionId(1)).is_err());
        let empty = RoiMask {
            bounds: PixelRect::new(0, 0, 0, 0).unwrap(),
            width: 0,
            height: 0,
            data: vec![],
        };
        assert!(MaskRow::from_roi(MaskId(1), 1, &empty, RevisionId(1)).is_err());
    }
}
