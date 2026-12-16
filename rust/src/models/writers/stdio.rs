// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # Stdout table writer
//!
//! Async writer for Arrow IPC, CSV and NDJSON on stdout.
//!
//! CSV and NDJSON are encoded one table at a time and written through
//! `tokio::io::Stdout`. CSV requires the `csv` feature and NDJSON requires
//! the `json` feature.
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
use std::pin::Pin;

use futures_util::sink::SinkExt;
use minarrow::{Field, TableV};
#[cfg(any(feature = "csv", feature = "json"))]
use tokio::io::AsyncWriteExt;
use tokio::io::Stdout;

use crate::compression::Compression;
use crate::enums::{Format, IPCMessageProtocol};
#[cfg(feature = "csv")]
use crate::models::encoders::csv::CsvEncodeOptions;
#[cfg(feature = "json")]
use crate::models::encoders::json::{JsonEncodeOptions, JsonFormat};
#[cfg(feature = "csv")]
use crate::models::writers::csv::CsvWriter;
#[cfg(feature = "json")]
use crate::models::writers::json::JsonWriter;
use crate::models::sinks::table_sink::TableSink64;
use crate::traits::transport_writer::IPCTransportWriter;

enum Output {
    /// Arrow IPC stream.
    Ipc(TableSink64<Stdout>),
    /// CSV text. The header is written with the first table only.
    #[cfg(feature = "csv")]
    Csv {
        schema: Vec<Field>,
        options: CsvEncodeOptions,
        stdout: Stdout,
    },
    /// Newline-delimited JSON text.
    #[cfg(feature = "json")]
    Ndjson {
        schema: Vec<Field>,
        options: JsonEncodeOptions,
        stdout: Stdout,
    },
}

/// Async table writer to stdout for Arrow IPC, CSV and NDJSON.
pub struct StdoutTableWriter {
    output: Output,
}

impl StdoutTableWriter {
    /// Create a new stdout table writer with the given schema.
    ///
    /// Pass `None` for `compression` to write uncompressed batches.
    ///
    /// Uses `IPCMessageProtocol::Stream` - the unbounded protocol suited
    /// for pipe-based transport where the total number of batches is not
    /// known up front.
    pub fn new(schema: Vec<Field>, compression: Option<Compression>) -> io::Result<Self> {
        let stdout = tokio::io::stdout();
        let sink = TableSink64::new(stdout, schema, IPCMessageProtocol::Stream, compression)?;
        Ok(Self { output: Output::Ipc(sink) })
    }

    /// Open stdout in the selected format with default encode options.
    ///
    /// `compression` applies to Arrow IPC.
    ///
    /// Returns `InvalidInput` for Parquet or a disabled text format.
    pub fn for_format(
        format: Format,
        schema: Vec<Field>,
        compression: Option<Compression>,
    ) -> io::Result<Self> {
        match format {
            Format::Ipc => Self::new(schema, compression),
            #[cfg(feature = "csv")]
            Format::Csv => Ok(Self::csv(schema, CsvEncodeOptions::default())),
            #[cfg(feature = "json")]
            Format::Json => Ok(Self::ndjson(schema, JsonEncodeOptions::default())),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("stdout does not support the {other:?} format in this build"),
            )),
        }
    }

    /// Write CSV to stdout.
    ///
    /// `options.write_header` controls the header row, which is written once
    /// before the first table.
    #[cfg(feature = "csv")]
    pub fn csv(schema: Vec<Field>, options: CsvEncodeOptions) -> Self {
        Self {
            output: Output::Csv { schema, options, stdout: tokio::io::stdout() },
        }
    }

    /// Write NDJSON to stdout. Sets `options.format` to `JsonFormat::Ndjson`.
    #[cfg(feature = "json")]
    pub fn ndjson(schema: Vec<Field>, mut options: JsonEncodeOptions) -> Self {
        options.format = JsonFormat::Ndjson;
        Self {
            output: Output::Ndjson { schema, options, stdout: tokio::io::stdout() },
        }
    }
}

impl IPCTransportWriter for StdoutTableWriter {
    /// Get the schema used for this writer.
    fn schema(&self) -> &[Field] {
        match &self.output {
            Output::Ipc(sink) => &sink.schema,
            #[cfg(feature = "csv")]
            Output::Csv { schema, .. } => schema,
            #[cfg(feature = "json")]
            Output::Ndjson { schema, .. } => schema,
        }
    }

    /// Register a dictionary for categorical columns.
    ///
    /// Applies to Arrow IPC. Text formats write categorical values as text.
    #[allow(irrefutable_let_patterns)]
    fn register_dictionary(&mut self, dict_id: i64, values: Vec<String>) {
        if let Output::Ipc(sink) = &mut self.output {
            sink.codec.register_dictionary(dict_id, values);
        }
    }

    /// Write a single table and flush.
    ///
    /// For Arrow IPC output, `metadata` supplies custom metadata for the
    /// record batch message. CSV and NDJSON output ignore this argument.
    async fn write_table(
        &mut self,
        table: impl Into<TableV> + Send,
        metadata: Option<&[(String, String)]>,
    ) -> io::Result<()> {
        let table = table.into();
        match &mut self.output {
            Output::Ipc(sink) => sink.write_frame(table, metadata).await?,
            #[cfg(feature = "csv")]
            Output::Csv { options, stdout, .. } => {
                let mut writer = CsvWriter::with_options(Vec::new(), options.clone());
                writer.write_table(&table.to_table())?;
                options.write_header = false;
                stdout.write_all(&writer.into_inner()).await?;
                stdout.flush().await?;
            }
            #[cfg(feature = "json")]
            Output::Ndjson { options, stdout, .. } => {
                let mut writer = JsonWriter::new(Vec::new(), options.clone());
                writer.write_table(&table.to_table())?;
                stdout.write_all(&writer.into_inner()).await?;
                stdout.flush().await?;
            }
        }
        Ok(())
    }

    /// Write all tables and close.
    #[allow(irrefutable_let_patterns)]
    async fn write_all_tables(
        &mut self,
        tables: Vec<impl Into<TableV> + Send>,
    ) -> io::Result<()> {
        if let Output::Ipc(sink) = &mut self.output {
            let mut sink = Pin::new(sink);
            for table in tables {
                SinkExt::send(&mut sink, table.into()).await?;
            }
            SinkExt::close(&mut sink).await?;
            return Ok(());
        }
        for table in tables {
            self.write_table(table, None).await?;
        }
        self.finish().await
    }

    /// Finalise the stream. Must be called after writing all tables.
    async fn finish(&mut self) -> io::Result<()> {
        match &mut self.output {
            Output::Ipc(sink) => SinkExt::close(sink).await,
            #[cfg(feature = "csv")]
            Output::Csv { stdout, .. } => stdout.flush().await,
            #[cfg(feature = "json")]
            Output::Ndjson { stdout, .. } => stdout.flush().await,
        }
    }
}
