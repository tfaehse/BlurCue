-- BlurCue project document (.blurcue), schema version 1.
--
-- One file holds exactly one source video (stored by reference) and exactly
-- one video timeline. This crate alone issues SQL against this schema.
--
-- Connection pragmas (WAL, foreign_keys, synchronous) are set at runtime by
-- the owning crate, not here: they are per-connection settings, not schema.

CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

-- The single source video, stored by reference. source_id starts at 1.
CREATE TABLE sources (
    source_id        INTEGER PRIMARY KEY,
    path             TEXT    NOT NULL,
    stream_index     INTEGER NOT NULL,
    fingerprint      TEXT    NOT NULL,
    bytes            INTEGER NOT NULL,
    duration_seconds REAL    NOT NULL,
    coded_width      INTEGER NOT NULL,
    coded_height     INTEGER NOT NULL,
    orientation      TEXT    NOT NULL,             -- deg0 | deg90 | deg180 | deg270
    time_base_num    INTEGER NOT NULL,
    time_base_den    INTEGER NOT NULL,
    start_pts        INTEGER NOT NULL,
    duration_pts     INTEGER NOT NULL DEFAULT 0
);

-- The video timeline: one row per presented frame, keyed by presentation
-- order index. Built incrementally during analysis / direct export. Distinct
-- frames with equal timestamps keep distinct presentation indices; nominal
-- fps is never stored or used.
CREATE TABLE frames (
    source_id           INTEGER NOT NULL REFERENCES sources(source_id),
    presentation_index  INTEGER NOT NULL,
    pts                 INTEGER NOT NULL,
    tb_num              INTEGER NOT NULL,
    tb_den              INTEGER NOT NULL,
    PRIMARY KEY (source_id, presentation_index)
);

-- Stable model class map (index == detector class channel).
CREATE TABLE class_map (
    class_id INTEGER PRIMARY KEY,
    name     TEXT NOT NULL
);

-- Project tracks. IDs are allocated by the document and stable across
-- sessions, independent of inference session IDs.
CREATE TABLE tracks (
    track_id   INTEGER PRIMARY KEY,
    class_id   INTEGER NOT NULL REFERENCES class_map(class_id),
    label      TEXT,
    origin     TEXT    NOT NULL,   -- detection | manual
    status     TEXT    NOT NULL,   -- active | ended
    end_frame  INTEGER,
    end_reason TEXT,               -- retired_window_expired | retired_recovery_failed
                                   -- | retired_box_only | ended_by_user | split_by_user
    revision   INTEGER NOT NULL
);

CREATE TABLE observations (
    obs_id           INTEGER PRIMARY KEY,
    track_id         INTEGER NOT NULL REFERENCES tracks(track_id),
    source_id        INTEGER NOT NULL REFERENCES sources(source_id),
    frame_index      INTEGER NOT NULL,
    x                REAL    NOT NULL,  -- normalized display space
    y                REAL    NOT NULL,
    w                REAL    NOT NULL,
    h                REAL    NOT NULL,
    origin           TEXT    NOT NULL,  -- detection | recovery | manual | manual_adjust
    score            REAL,
    mask_id          INTEGER REFERENCES masks(mask_id),
    generation       INTEGER NOT NULL,
    revision         INTEGER NOT NULL,
    anchor           TEXT,
    anchor_criterion TEXT,
    extent_from      INTEGER,
    extent_to        INTEGER,
    stale            INTEGER NOT NULL DEFAULT 0
);

-- At most one observation per track per presented frame.
CREATE UNIQUE INDEX observations_track_frame
    ON observations (track_id, source_id, frame_index);

-- Frame lookup for review/export reads.
CREATE INDEX observations_frame ON observations (source_id, frame_index);

CREATE INDEX observations_track ON observations (track_id);

-- Accepted ROI masks: compact bitpacked blobs, frame-local.
CREATE TABLE masks (
    mask_id  INTEGER PRIMARY KEY,
    obs_id   INTEGER NOT NULL REFERENCES observations(obs_id),
    bounds_x INTEGER NOT NULL,
    bounds_y INTEGER NOT NULL,
    bounds_w INTEGER NOT NULL,
    bounds_h INTEGER NOT NULL,
    width    INTEGER NOT NULL,
    height   INTEGER NOT NULL,
    data     BLOB    NOT NULL,
    revision INTEGER NOT NULL
);

CREATE INDEX masks_obs ON masks (obs_id);

-- Committed edit log (user edits, and undo/redo applied as new edits).
-- command_json / inverse_json are StoredCommand values (crate-internal enum).
-- prev_live_top links each edit to the previously-live edit so undo pops the
-- exact live chain; redo_stack holds popped commands until discarded.
CREATE TABLE edits (
    seq                INTEGER PRIMARY KEY,
    command_json       TEXT    NOT NULL,
    base_revision      INTEGER NOT NULL,
    resulting_revision INTEGER NOT NULL,
    applied_at_ms      INTEGER NOT NULL,
    inverse_json       TEXT    NOT NULL,
    prev_live_top      INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE redo_stack (
    entry_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    command_json  TEXT    NOT NULL,
    inverse_json  TEXT    NOT NULL,
    base_revision INTEGER NOT NULL
);

-- Explicit decisions to not redact a track over a span. Survive reanalysis;
-- generated observations are never written inside one.
CREATE TABLE suppressions (
    suppression_id INTEGER PRIMARY KEY,
    track_id       INTEGER NOT NULL REFERENCES tracks(track_id),
    from_frame     INTEGER NOT NULL,
    to_frame       INTEGER NOT NULL,
    revision       INTEGER NOT NULL
);

CREATE INDEX suppressions_track ON suppressions (track_id);

-- Analysis generations: 0 is the initial analysis; begin_generation(N+1)
-- starts a reanalysis whose ingested frames replace generated observations
-- of earlier generations (manual rows are never touched).
CREATE TABLE generations (
    generation    INTEGER PRIMARY KEY,
    created_at_ms INTEGER NOT NULL,
    settings_hash TEXT    NOT NULL,
    note          TEXT    NOT NULL
);

-- Inference-session ID -> project TrackId mapping, scoped to one generation
-- (session IDs restart per analysis run).
CREATE TABLE session_map (
    generation    INTEGER NOT NULL,
    session_track INTEGER NOT NULL,
    track_id      INTEGER NOT NULL REFERENCES tracks(track_id),
    PRIMARY KEY (generation, session_track)
);
