// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

/// The outcome of a single frame decoder step.
///
/// Communicates whether a full frame has been detected, whether more bytes are
/// required, or whether a protocol error has occurred.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecodeResult<F> {
    /// A complete logical frame was detected.
    ///
    /// - `frame`: The decoded frame of the target type.
    /// - `consumed`: The number of bytes from the buffer that should be discarded.
    Frame { frame: F, consumed: usize },

    /// The decoder requires more bytes to detect a full frame.
    ///
    /// No bytes should be removed from the buffer.
    NeedMore,
}

/// Specifies chunk sizing strategies for `DiskByteStream` and other stream sources.
///
/// Provides domain-appropriate defaults but allows override.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BufferChunkSize {
    /// File I/O: Default is 1 MiB chunks.
    FileIO,

    /// HTTP transfers: Default is 64 KiB.
    Http,

    /// WebSocket frames: Default is 32 KiB.
    WebSocket,

    /// QUIC/WebTransport streams: Default is 64 KiB.
    WebTransport,

    /// In-memory streams: Default is 512 KiB.
    InMemory,

    /// Custom chunk size.
    Custom(usize),
}

impl BufferChunkSize {
    /// Returns the configured chunk size in bytes.
    pub fn chunk_size(self) -> usize {
        match self {
            BufferChunkSize::FileIO => crate::constants::file_io_chunk_size(),
            BufferChunkSize::Http => crate::constants::http_chunk_size(),
            BufferChunkSize::WebSocket => crate::constants::websocket_chunk_size(),
            BufferChunkSize::WebTransport => crate::constants::webtransport_chunk_size(),
            BufferChunkSize::InMemory => crate::constants::inmemory_chunk_size(),
            BufferChunkSize::Custom(n) => n,
        }
    }
}

/// Arrow framing protocol.
///
/// There are two variants: one for bounded files and one for unbounded streams.
/// Each defines its own termination markers, in line with the official
/// [Apache Arrow IPC specification](https://arrow.apache.org/docs/format/Columnar.html#ipc-streaming-format).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IPCMessageProtocol {
    /// **Unbounded**: Arrow IPC stream protocol.
    Stream,

    /// **Bounded**: Arrow IPC file protocol.
    File,
}

/// Arrow message types.
///
/// Maps directly to message headers defined by the Arrow IPC specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MessageType {
    /// Schema definition message.
    Schema,

    /// Record batch payload.
    RecordBatch,

    /// Dictionary batch payload.
    DictionaryBatch,

    /// Unrecognised or unsupported message type.
    Unknown,
}

/// State machine for stream message batching.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BatchState {
    /// Schema has not yet been received.
    NeedSchema,

    /// Ready to emit batches.
    Ready,

    /// End of stream reached.
    Done,
}

/// State machine for stream writers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WriterState {
    /// Fresh writer, no schema written yet.
    Fresh,

    /// Schema has been written, can emit batches.
    SchemaDone,

    /// Writer closed, no further messages may be written.
    Closed,
}

/// Table formats supported by Lightstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Arrow IPC.
    Ipc,
    /// Apache Parquet.
    Parquet,
    /// Comma-separated text.
    Csv,
    /// JSON. Stdio uses newline-delimited JSON.
    Json,
}

impl Format {
    /// Parse a format name.
    ///
    /// Accepts `ipc`, `arrow` and `feather` for Arrow IPC, `parquet`, `csv`
    /// and `json`. Returns `None` for any other name.
    pub fn parse_name(name: &str) -> Option<Self> {
        match name {
            "ipc" | "arrow" | "feather" => Some(Format::Ipc),
            "parquet" => Some(Format::Parquet),
            "csv" => Some(Format::Csv),
            "json" => Some(Format::Json),
            _ => None,
        }
    }

    /// Infer the format from a file extension.
    ///
    /// Accepts `arrow`, `ipc` and `feather` for Arrow IPC, `parquet` and `pq`,
    /// `csv`, and `json`, `jsonl` and `ndjson`. Returns `None` for any other
    /// or missing extension.
    pub fn infer(path: &std::path::Path) -> Option<Self> {
        match path.extension()?.to_str()? {
            "arrow" | "ipc" | "feather" => Some(Format::Ipc),
            "parquet" | "pq" => Some(Format::Parquet),
            "csv" => Some(Format::Csv),
            "json" | "jsonl" | "ndjson" => Some(Format::Json),
            _ => None,
        }
    }
}

#[cfg(feature = "datetime")]
pub(crate) fn temporal_unit(dtype: &minarrow::ArrowType) -> Option<minarrow::TimeUnit> {
    use minarrow::{ArrowType, TimeUnit};
    match dtype {
        ArrowType::Date32 => Some(TimeUnit::Days),
        ArrowType::Date64 => Some(TimeUnit::Milliseconds),
        ArrowType::Time32(unit)
        | ArrowType::Time64(unit)
        | ArrowType::Timestamp(unit, _)
        | ArrowType::Duration32(unit)
        | ArrowType::Duration64(unit) => Some(*unit),
        _ => None,
    }
}
