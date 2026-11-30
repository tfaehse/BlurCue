//! Embedded schema definition.
//!
//! The on-disk schema lives in `schema/001_initial.sql` and is compiled into
//! the binary. This crate alone interprets it; no other crate may issue
//! project SQL.

/// Current on-disk schema version written by `create` and required by `open`.
pub const SCHEMA_VERSION: i64 = 1;

/// Schema DDL, embedded at compile time.
pub(crate) const INITIAL_SQL: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/schema/001_initial.sql"
));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_sql_is_nonempty() {
        const _: () = assert!(SCHEMA_VERSION >= 1);
        assert!(INITIAL_SQL.contains("CREATE TABLE meta"));
        assert!(INITIAL_SQL.contains("CREATE TABLE observations"));
    }
}
