-- Schema v4: index session_map by (track_id, generation) so cross-generation
-- reconciliation queries during reanalysis avoid full table scans.
CREATE INDEX IF NOT EXISTS session_map_track
    ON session_map (track_id, generation);
