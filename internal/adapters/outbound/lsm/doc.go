// Package lsm is the durable record log: a small LSM storage engine that
// implements ports.RecordLog with the standard library only.
//
// # Write path
//
// Append takes the next sequence, writes the version to the write-ahead log
// and fsyncs before it returns. The version then goes into a sorted
// in-memory table. When that table passes a size threshold it is written
// out as an immutable SSTable and a new WAL is started. When there are
// enough tables they are merged into one. A merge keeps every version,
// because as-of reads can name any past sequence.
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
// process died; it is cut off. Anything else that fails a check, in any
// file, makes Open or the read that hits it return an error wrapping
// domain.ErrCorrupt. Nothing is repaired or skipped silently.
//
// # Concurrency
//
// Any number of goroutines may call the store. Writes are serialised.
// Reads run in parallel with each other and with the disk work of a write,
// flush or merge, and wait only for the short in-memory swap at its end.
package lsm
