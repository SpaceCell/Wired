// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # Synchronous Unix domain socket table writer
//!
//! Blocking counterpart of [`UdsTableWriter`] over `std::os::unix::net`,
//! for writers that run on a dedicated thread with no async runtime.
//!
//! Wraps a [`SyncTableSink`] over a `UnixStream`, as [`UdsTableWriter`] wraps
//! the async table sink. The wire format is the Arrow IPC stream protocol
//! with 64-byte aligned frames, identical to [`UdsTableWriter`], and either
//! UDS reader receives the tables.
//!
//! Both peer roles are supported. [`SyncUdsTableWriter::connect`] reaches a
//! listening socket path, and [`SyncUdsTableWriter::accept`] serves the next
//! inbound connection on a bound `UnixListener`.
//!
//! [`SyncTableSink`]: crate::models::sinks::sync_table_sink::SyncTableSink
//! [`UdsTableWriter`]: crate::models::writers::uds::UdsTableWriter

use std::io;
use std::net::Shutdown;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;

use minarrow::{Field, Table, TableV, Vec64};

use crate::compression::Compression;
use crate::models::sinks::sync_table_sink::SyncTableSink;

/// Sync Arrow IPC writer over a Unix domain socket connection.
///
/// Writes Arrow IPC stream protocol data with `Vec64<u8>` 64-byte SIMD
/// aligned encoding, matching the Arrow IPC frame decoder on the read side.
/// Writes block the calling thread until the socket accepts the bytes.
pub struct SyncUdsTableWriter {
    sink: SyncTableSink<UnixStream, Vec64<u8>>,
}

impl SyncUdsTableWriter {
    /// Connect to a UDS server and prepare to write Arrow IPC tables.
    /// Pass `None` for `compression` to write uncompressed batches.
    ///
    /// Uses `IPCMessageProtocol::Stream` - the unbounded protocol suited
    /// for network transport where the total number of batches is not
    /// known up front.
    pub fn connect(
        path: impl AsRef<Path>,
        schema: Vec<Field>,
        compression: Option<Compression>,
    ) -> io::Result<Self> {
        let stream = UnixStream::connect(path)?;
        Ok(Self::from_stream(stream, schema, compression))
    }

    /// Accept the next inbound connection and prepare to write Arrow IPC
    /// tables to it.
    ///
    /// Serves the accepting peer role. The caller binds the listener,
    /// e.g. via `UnixListener::bind`, and holds it across connections.
    /// Pass `None` for `compression` to write uncompressed batches.
    pub fn accept(
        listener: &UnixListener,
        schema: Vec<Field>,
        compression: Option<Compression>,
    ) -> io::Result<Self> {
        let (stream, _) = listener.accept()?;
        Ok(Self::from_stream(stream, schema, compression))
    }

    /// Wrap an existing connected `UnixStream` as a table writer.
    pub fn from_stream(
        stream: UnixStream,
        schema: Vec<Field>,
        compression: Option<Compression>,
    ) -> Self {
        let sink = SyncTableSink::new(stream, schema, compression);
        Self { sink }
    }

    /// Get the schema used for this writer.
    pub fn schema(&self) -> &[Field] {
        self.sink.schema()
    }

    /// Register a dictionary for categorical columns.
    pub fn register_dictionary(&mut self, dict_id: i64, values: Vec<String>) {
        self.sink.register_dictionary(dict_id, values);
    }

    /// Write a single table and send its frames to the socket.
    ///
    /// Pass `Some(pairs)` to attach custom metadata to the Arrow IPC record
    /// batch message. Pass `None` to omit custom metadata.
    pub fn write_table(
        &mut self,
        table: impl Into<TableV>,
        metadata: Option<&[(String, String)]>,
    ) -> io::Result<()> {
        self.sink.write_table(table, metadata)
    }

    /// Write all tables and close.
    pub fn write_all_tables<I>(&mut self, tables: I) -> io::Result<()>
    where
        I: IntoIterator<Item = Table>,
    {
        for table in tables {
            self.sink.write_table(table, None)?;
        }
        self.finish()
    }

    /// Finalise the stream. Must be called after writing all tables.
    ///
    /// Writes the end-of-stream marker and shuts down the write direction of
    /// the socket, as the async writer does on close.
    pub fn finish(&mut self) -> io::Result<()> {
        self.sink.finish()?;
        match self.sink.sink_mut().shutdown(Shutdown::Write) {
            // The peer may already have closed after reading the marker.
            Err(e) if e.kind() == io::ErrorKind::NotConnected => Ok(()),
            other => other,
        }
    }
}
