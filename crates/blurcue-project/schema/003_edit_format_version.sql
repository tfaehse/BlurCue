-- Schema v3: versioned edit-log payloads.
--
-- edits.command_json / inverse_json and redo_stack.command_json /
-- inverse_json hold serialized StoredCommand values whose JSON tags follow
-- the crate's enum variant names. Every row now records the payload format
-- it was written in, so a later build that renames or reshapes a variant
-- decodes old rows through an explicit upgrade instead of failing (or
-- silently misreading) the user's undo history. Rows written before this
-- column existed are format 1, the format this column was introduced with.
ALTER TABLE edits ADD COLUMN format_version INTEGER NOT NULL DEFAULT 1;
ALTER TABLE redo_stack ADD COLUMN format_version INTEGER NOT NULL DEFAULT 1;
