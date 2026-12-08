-- Schema v2: mask payloads referenced from the edit log.
--
-- Edit log rows (edits.command_json / inverse_json) used to carry every
-- mask's bitpacked data inline as a JSON number array (~3.5x its size).
-- Logged mask rows now name their data by SHA-256; the bytes live here once,
-- deduplicated. Legacy rows with inline data keep parsing unchanged.
CREATE TABLE edit_mask_blobs (
    sha256 TEXT PRIMARY KEY,
    data   BLOB NOT NULL
) WITHOUT ROWID;
