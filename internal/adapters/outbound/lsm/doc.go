// Package lsm is the durable record log: a small LSM storage engine that
// implements ports.RecordLog with the standard library only.
//
// # Write path
//
// Append takes the next sequence, writes the version to the write-ahead log
// and fsyncs before it returns. The version then goes into a sorted
// in-memory table. When that table passes a size threshold, the append that
// crossed it writes the table out as an immutable SSTable and starts a new
// WAL before it returns.
//
// A background goroutine merges tables. It joins a few neighbouring tables
// of similar size into one (size-tiered), so each version is rewritten
// about once per size tier and not once per merge. A merge keeps every
// version, because as-of reads can name any past sequence.
//
// # Keys
//
// A version is keyed by (record ID, sequence). IDs are compared as bytes.
// Versions are stored IDs ascending and, within an ID, newest first, so the
// newest version at or before an as-of is the first one a seek lands on.
//
// # Files
//
//	LOCK        flock target; a second open of the directory is refused
//	MANIFEST    the live WAL number and the live tables, replaced atomically
//	NNNNNN.wal  the one live write-ahead log
//	NNNNNN.sst  immutable sorted tables
//	*.tmp       a file being written; removed on open
//	NNNNNN.wal.OFFSET.N.torn
//	            bytes cut off a WAL under RecoverTornTail; one file per
//	            recovery, never overwritten, read or removed
//
// The byte layouts are described next to the code that writes them: wal.go,
// sstable.go and manifest.go. Every byte of every file is covered by a
// CRC-32C or compared against a constant.
//
// # Crash safety
//
// The manifest is the only source of truth about which files are live, and
// replacing it is the commit point of a flush and of a merge. A file is
// made durable under its final name before a manifest names it, and is
// deleted only after a manifest that no longer names it is durable. So a
// crash at any step leaves a manifest whose files are all complete, plus
// possibly files no manifest names, which open deletes.
//
// # Recovery
//
// Open loads the manifest, removes temp files and files the manifest does
// not name, opens the tables and replays the WAL. A final WAL entry that
// stops short of its declared length was a write in progress when the
// process died; it is cut off. So is a tail that is all zero bytes, which
// is what a filesystem leaves when it grew the file but lost the data. A
// lost sector under acknowledged writes reads back as zeros too and looks
// the same, so a zero-tail cut is always reported through TailRecovery,
// and Options.StrictZeroTail refuses it instead.
//
// Anything else that fails a check, in any file, makes Open or the read
// that hits it return an error wrapping domain.ErrCorrupt. Nothing else is
// repaired or skipped, unless Options.RecoverTornTail is set: then a
// damaged tail of the WAL is saved to a new ".torn" file, cut off and
// reported.
//
// # Concurrency
//
// Any number of goroutines may call the store. Writes are serialised: one
// append at a time, each waiting for its own fsync.
//
// What an append can wait for, beyond its own fsync:
//
//   - A flush. The append that fills the memtable writes the table itself,
//     and other appends queue behind it. That is one memtable of data,
//     4 MiB by default.
//   - The end of a merge. A merge builds its table without holding the
//     write lock, then takes it to replace the manifest: one small file
//     written and fsynced, whatever the size of the merge.
//   - A long read. Reads hold a shared lock for their whole duration, and a
//     flush or merge takes that lock exclusively for a moment to install
//     its result. Scan reads every table and builds its full result under
//     the lock, so a Scan of a large store can hold up a flush, and the
//     appends behind it, for as long as the Scan runs.
//
// Reads run in parallel with each other and with the disk work of an
// append, flush or merge.
//
// # When background merges fail
//
// A merge that fails before its manifest update changes nothing, and the
// store keeps taking writes. The failure is kept (BackgroundError), counted
// (BackgroundFailures) and passed to Options.OnBackgroundError, and only a
// background merge that succeeds clears it. If merges keep failing, tables
// pile up; at Options.MaxTables Append returns ErrTooManyTables until a
// merge gets through.
//
// # As-of
//
// Get and Scan take an absolute sequence. Zero means "before the first
// write" at this layer and returns nothing; the service resolves "zero
// means now" before it calls the log.
//
// # Checking a store
//
// Reads check the blocks they touch. Verify reads everything, and
// Options.VerifyOnOpen runs it at start-up.
package lsm
