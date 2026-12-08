// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # Stdin table reader
//!
//! Async reader for Arrow IPC, CSV and NDJSON on stdin.
//!
//! CSV and NDJSON decoding runs on a dedicated thread. A bounded channel
//! limits the number of decoded tables waiting to be read. CSV requires
//! the `csv` feature and NDJSON requires the `json` feature.
//!
//! ## Continuous streaming
//!
//! `StdinTableReader` implements `Stream<Item = io::Result<Table>>`, so it
//! can be used with `StreamExt` for pipe-based streaming:
//!
//! ```rust,no_run
//! use futures_util::StreamExt;
//! # async fn run() -> std::io::Result<()> {
//! # use lightstream::models::readers::stdio::StdinTableReader;
//! let mut reader = StdinTableReader::new(None);
//! while let Some(result) = reader.next().await {
//!     let table = result?;
//!     // process each batch as it arrives from the pipe
//! }
//! # Ok(()) }
//! ```
//!
//! ## CLI pipeline example
//!
//! ```bash
//! producer | my_tool | consumer
//! ```
//!
//! Where `my_tool` uses `StdinTableReader` to read tables and
//! `StdoutTableWriter` to write them.

use std::io;
#[cfg(any(feature = "csv", feature = "json"))]
use std::io::BufReader;
use std::pin::Pin;
use std::task::{Context, Poll};
#[cfg(any(feature = "csv", feature = "json"))]
use std::thread;

use futures_core::Stream;
use futures_util::StreamExt;
use minarrow::{Field, SuperTable, Table, Vec64};
use tokio::sync::mpsc;

use crate::enums::{BufferChunkSize, Format, IPCMessageProtocol};
use crate::models::decoders::limits::DecodeLimits;
#[cfg(feature = "csv")]
use crate::models::decoders::csv::CsvDecodeOptions;
#[cfg(feature = "json")]
use crate::models::decoders::json::JsonDecodeOptions;
#[cfg(feature = "csv")]
use crate::models::readers::csv::CsvReader;
use crate::models::readers::ipc::table::{TableReader, combine_batches_to_table};
#[cfg(feature = "json")]
use crate::models::readers::json::JsonReader;
#[cfg(feature = "json")]
use crate::models::encoders::json::JsonFormat;
use crate::models::streams::stdio::{StdinByteStream, from_stdin, from_stdin_default};
use crate::traits::transport_reader::IPCTransportReader;

/// Default batch size in rows for text input.
pub const TEXT_BATCH_SIZE: usize = 65_536;

/// Tables buffered between the text decoding thread and the async stream.
#[cfg(any(feature = "csv", feature = "json"))]
const TEXT_CHANNEL_DEPTH: usize = 2;

enum Inner {
    /// Arrow IPC decoded from the async stdin stream.
    Ipc(TableReader<Vec64<u8>>),
    /// Text decoded by a blocking reader on a dedicated thread.
    #[cfg_attr(not(any(feature = "csv", feature = "json")), allow(dead_code))]
    Text {
        tables: mpsc::Receiver<io::Result<Table>>,
        schema: Option<Vec<Field>>,
    },
}

/// Async table reader over stdin for Arrow IPC, CSV and NDJSON.
///
/// Implements `Stream<Item = io::Result<Table>>`.
pub struct StdinTableReader {
    inner: Inner,
}

impl StdinTableReader {
    /// Create a stdin table reader with default settings.
    ///
    /// Uses `IPCMessageProtocol::Stream` and a 64 KiB chunk size.
    pub fn new(limits: Option<DecodeLimits>) -> Self {
        let stream = from_stdin_default();
        let inner = TableReader::<Vec64<u8>>::new(
            stream,
            BufferChunkSize::InMemory.chunk_size(),
            IPCMessageProtocol::Stream,
            limits,
        );
        Self { inner: Inner::Ipc(inner) }
    }

    /// Create a stdin table reader with explicit chunk size and protocol.
    pub fn new_with(
        chunk_size: BufferChunkSize,
        protocol: IPCMessageProtocol,
        limits: Option<DecodeLimits>,
    ) -> Self {
        let stream = from_stdin(chunk_size);
        let inner =
            TableReader::<Vec64<u8>>::new(stream, chunk_size.chunk_size(), protocol, limits);
        Self { inner: Inner::Ipc(inner) }
    }

    /// Wrap an existing `StdinByteStream` as a table reader.
    pub fn from_stream(
        stream: StdinByteStream,
        protocol: IPCMessageProtocol,
        limits: Option<DecodeLimits>,
    ) -> Self {
        let inner = TableReader::<Vec64<u8>>::new(
            stream,
            BufferChunkSize::InMemory.chunk_size(),
            protocol,
            limits,
        );
        Self { inner: Inner::Ipc(inner) }
    }

    /// Open stdin in the selected format with default decode options.
    ///
    /// `limits` applies to Arrow IPC. Text batches use [`TEXT_BATCH_SIZE`].
    /// JSON decoding fails without a schema. Supply one through `Self::ndjson`.
    ///
    /// Returns `InvalidInput` for Parquet or a disabled text format.
    pub fn for_format(format: Format, limits: Option<DecodeLimits>) -> io::Result<Self> {
        match format {
            Format::Ipc => Ok(Self::new(limits)),
            #[cfg(feature = "csv")]
            Format::Csv => Ok(Self::csv(CsvDecodeOptions::default(), TEXT_BATCH_SIZE)),
            #[cfg(feature = "json")]
            Format::Json => Ok(Self::ndjson(JsonDecodeOptions::default(), TEXT_BATCH_SIZE)),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("stdin does not support the {other:?} format in this build"),
            )),
        }
    }

    /// Read CSV in batches of up to `batch_size` rows.
    ///
    /// A batch also ends when stdin has no further buffered input after a
    /// complete row, so rows from a live pipe are emitted as they arrive.
    #[cfg(feature = "csv")]
    pub fn csv(options: CsvDecodeOptions, batch_size: usize) -> Self {
        let reader = CsvReader::from_reader(BufReader::new(io::stdin()), options, batch_size)
            .batch_on_arrival();
        Self::spawn_decoder(move || {
            let mut reader = reader;
            move || reader.next_batch()
        })
    }

    /// Read NDJSON in batches of up to `batch_size` rows.
    ///
    /// A batch also ends when stdin has no further buffered input after a
    /// complete line, so rows from a live pipe are emitted as they arrive.
    ///
    /// Set `options.schema` to the expected schema.
    #[cfg(feature = "json")]
    pub fn ndjson(options: JsonDecodeOptions, batch_size: usize) -> Self {
        let reader = JsonReader::from_reader(
            BufReader::new(io::stdin()),
            JsonFormat::Ndjson,
            options,
            batch_size,
        )
        .batch_on_arrival();
        Self::spawn_decoder(move || {
            let mut reader = reader;
            move || reader.next_batch()
        })
    }

    /// Decode tables on a worker thread until EOF, a decode error or a
    /// failed channel send. A blocking stdin read can continue after the
    /// receiver is dropped.
    #[cfg(any(feature = "csv", feature = "json"))]
    fn spawn_decoder<M, F>(make: M) -> Self
    where
        M: FnOnce() -> F + Send + 'static,
        F: FnMut() -> io::Result<Option<Table>>,
    {
        let (tx, tables) = mpsc::channel(TEXT_CHANNEL_DEPTH);
        thread::spawn(move || {
            let mut next_batch = make();
            loop {
                match next_batch() {
                    Ok(Some(table)) => {
                        if tx.blocking_send(Ok(table)).is_err() {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(e));
                        break;
                    }
                }
            }
        });
        Self { inner: Inner::Text { tables, schema: None } }
    }
}

impl IPCTransportReader for StdinTableReader {
    /// Read all tables from stdin until EOF.
    async fn read_all_tables(self) -> io::Result<Vec<Table>> {
        self.read_tables(None).await
    }

    /// Read up to `n` tables. If `n` is `None`, read until EOF.
    async fn read_tables(mut self, n: Option<usize>) -> io::Result<Vec<Table>> {
        let mut tables = Vec::new();
        while let Some(table) = self.next().await {
            tables.push(table?);
            if n.is_some_and(|max| tables.len() >= max) {
                break;
            }
        }
        Ok(tables)
    }

    /// Read batches and assemble into a `SuperTable`.
    ///
    /// If `n` is `None`, read until EOF.
    async fn read_to_super_table(
        self,
        name: Option<String>,
        n: Option<usize>,
    ) -> io::Result<SuperTable> {
        let batches = self.read_tables(n).await?.into_iter().map(std::sync::Arc::new).collect();
        Ok(SuperTable::from_batches(
            batches,
            Some(name.unwrap_or_else(|| "SuperTable".to_string())),
        ))
    }

    /// Read all batches and concatenate into a single `Table`.
    async fn combine_to_table(self, name: Option<String>) -> io::Result<Table> {
        combine_batches_to_table(self.read_tables(None).await?, name)
    }

    /// Return the decoded schema, if available after the first schema message.
    ///
    /// For CSV and NDJSON the schema is that of the first table read.
    fn schema(&self) -> Option<&[Field]> {
        match &self.inner {
            Inner::Ipc(reader) => reader.schema(),
            Inner::Text { schema, .. } => schema.as_deref(),
        }
    }

    /// Read the next table from stdin, or `None` on EOF.
    async fn read_next(&mut self) -> io::Result<Option<Table>> {
        self.next().await.transpose()
    }
}

impl Default for StdinTableReader {
    fn default() -> Self {
        Self::new(None)
    }
}

impl Stream for StdinTableReader {
    type Item = io::Result<Table>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let me = self.get_mut();
        match &mut me.inner {
            Inner::Ipc(reader) => Pin::new(reader).poll_next(cx),
            Inner::Text { tables, schema } => {
                let polled = tables.poll_recv(cx);
                if let Poll::Ready(Some(Ok(table))) = &polled
                    && schema.is_none()
                {
                    *schema = Some(table.cols.iter().map(|c| c.field.as_ref().clone()).collect());
                }
                polled
            }
        }
    }
}
