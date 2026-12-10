//! Embedded schema definition and transactional migration runner.
//!
//! The on-disk schema lives in `schema/001_initial.sql` and is compiled into
//! the binary. This crate alone interprets it; no other crate may issue
//! project SQL.

use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::backup::Backup;
use rusqlite::{Connection, OpenFlags, TransactionBehavior, params};

use crate::observations::META_SCHEMA_VERSION;
use crate::{ProjectError, ProjectResult};

/// Lowest on-disk schema version this build knows how to migrate from.
pub const MIN_SUPPORTED_SCHEMA_VERSION: i64 = 1;

/// Current on-disk schema version written by `create` and targeted by `open`.
pub const SCHEMA_VERSION: i64 = 4;

/// Schema DDL, embedded at compile time.
pub(crate) const INITIAL_SQL: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/schema/001_initial.sql"
));

/// One forward schema migration step (`from -> to`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Migration {
    pub from: i64,
    pub to: i64,
    pub sql: &'static str,
}

/// Ordered forward migrations from `MIN_SUPPORTED_SCHEMA_VERSION` to
/// `SCHEMA_VERSION`. Append new steps here when bumping `SCHEMA_VERSION`.
pub(crate) const MIGRATIONS: &[Migration] = &[
    Migration {
        from: 1,
        to: 2,
        sql: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/schema/002_edit_mask_blobs.sql"
        )),
    },
    Migration {
        from: 2,
        to: 3,
        sql: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/schema/003_edit_format_version.sql"
        )),
    },
    Migration {
        from: 3,
        to: 4,
        sql: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/schema/004_session_map_index.sql"
        )),
    },
];

/// Path for the pre-migration backup copy written before upgrading a document.
fn backup_path_for(path: &Path, from_version: i64) -> PathBuf {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "project.blurcue".into());
    path.with_file_name(format!("{name}.v{from_version}.bak"))
}

/// Upgrades `conn` from `found` to `target` using `migrations`.
///
/// * Versions `< MIN_SUPPORTED_SCHEMA_VERSION` or `> target` (or gaps in the
///   migration chain) fail with [`ProjectError::UnsupportedSchema`] BEFORE any
///   write or backup occurs.
/// * When `found == target`, returns `Ok(false)` with zero writes.
/// * When upgrading, writes a consistent pre-migration SQLite backup alongside
///   `path` (if one does not already exist) and applies each step inside an
///   `IMMEDIATE` transaction with `PRAGMA foreign_key_check`.
pub(crate) fn migrate_if_needed(
    conn: &mut Connection,
    path: &Path,
    found: i64,
    target: i64,
    migrations: &[Migration],
) -> ProjectResult<bool> {
    if found == target {
        return Ok(false);
    }
    if found < MIN_SUPPORTED_SCHEMA_VERSION || found > target {
        return Err(ProjectError::UnsupportedSchema {
            found,
            supported: target,
        });
    }

    // Resolve the full chain before mutating anything.
    let mut plan: Vec<&Migration> = Vec::new();
    let mut cur = found;
    while cur < target {
        let Some(step) = migrations.iter().find(|m| m.from == cur && m.to == cur + 1) else {
            return Err(ProjectError::UnsupportedSchema {
                found,
                supported: target,
            });
        };
        plan.push(step);
        cur = step.to;
    }

    // Write a durable pre-migration backup before the first schema write.
    let backup_path = backup_path_for(path, found);
    if !backup_path.exists() {
        let mut dst = Connection::open_with_flags(
            &backup_path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
        )?;
        {
            let backup = Backup::new(conn, &mut dst)?;
            backup.run_to_completion(256, Duration::from_millis(1), None)?;
        }
        drop(dst);
        if let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&backup_path)
        {
            let _ = file.sync_all();
        }
    }

    for step in plan {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(step.sql)?;
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            params![META_SCHEMA_VERSION, step.to.to_string()],
        )?;
        let fk_violations: i64 = tx
            .prepare("PRAGMA foreign_key_check")?
            .query_map([], |_| Ok(1i64))?
            .count() as i64;
        if fk_violations > 0 {
            return Err(ProjectError::Corrupt(format!(
                "migration v{}->v{} left {fk_violations} foreign-key violation(s)",
                step.from, step.to
            )));
        }
        tx.commit()?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db(name: &str) -> (PathBuf, Connection) {
        let dir = std::env::temp_dir().join(format!("blurcue-schema-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.blurcue"));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(backup_path_for(&path, 1));
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(INITIAL_SQL).unwrap();
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?1, '1')",
            params![META_SCHEMA_VERSION],
        )
        .unwrap();
        (path, conn)
    }

    #[test]
    fn embedded_sql_is_nonempty() {
        const _: () = assert!(SCHEMA_VERSION >= 1);
        assert!(INITIAL_SQL.contains("CREATE TABLE meta"));
        assert!(INITIAL_SQL.contains("CREATE TABLE observations"));
    }

    #[test]
    fn migration_chain_upgrades_transactional_and_writes_backup() {
        let (path, mut conn) = temp_db("chain");
        let steps = [
            Migration {
                from: 1,
                to: 2,
                sql: "ALTER TABLE tracks ADD COLUMN color TEXT NOT NULL DEFAULT '';",
            },
            Migration {
                from: 2,
                to: 3,
                sql: "CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL);",
            },
        ];

        let migrated = migrate_if_needed(&mut conn, &path, 1, 3, &steps).unwrap();
        assert!(migrated);
        let ver: String = conn
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                params![META_SCHEMA_VERSION],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(ver, "3");

        // Backup preserves original v1 state.
        let bak = backup_path_for(&path, 1);
        assert!(bak.is_file());
        let bak_conn = Connection::open(&bak).unwrap();
        let bak_ver: String = bak_conn
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                params![META_SCHEMA_VERSION],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(bak_ver, "1");

        // Running again at target is a no-op.
        assert!(!migrate_if_needed(&mut conn, &path, 3, 3, &steps).unwrap());
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&bak);
    }

    #[test]
    fn failed_migration_rolls_back_and_rejects_future_versions() {
        let (path, mut conn) = temp_db("rollback");
        let err = migrate_if_needed(&mut conn, &path, 99, 1, &[]).unwrap_err();
        assert!(matches!(
            err,
            ProjectError::UnsupportedSchema {
                found: 99,
                supported: 1
            }
        ));
        assert!(!backup_path_for(&path, 99).exists());

        let broken = [Migration {
            from: 1,
            to: 2,
            sql: "THIS IS NOT VALID SQL;",
        }];
        assert!(migrate_if_needed(&mut conn, &path, 1, 2, &broken).is_err());
        let ver: String = conn
            .query_row(
                "SELECT value FROM meta WHERE key = ?1",
                params![META_SCHEMA_VERSION],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(ver, "1");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(backup_path_for(&path, 1));
    }
}
