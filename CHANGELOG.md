# Changelog

Notable changes are recorded from 0.5.0 onward.

## Unreleased

### Enhancements

- Added `SyncTableReader`, a blocking Arrow IPC reader for `std::io::Read` sources, using the same decoder and `DecodeLimits` as `TableReader`.
- Added `SyncUdsTableReader` and `SyncUdsTableWriter` under the `uds` feature for blocking Unix domain socket feeds. These are compatible with asynchronous peers due to the process boundary.
- Added `SyncTableSink`, a blocking Arrow IPC sink for `std::io::Write` destinations, with reusable encoding buffers.
- Added `SyncWebSocketTableReader` and `SyncWebSocketTableWriter` under the `websocket` feature for blocking plaintext WebSocket feeds, with the same wire format, `DecodeLimits` and `Compression` options as the async types.
- Added `SyncWebSocketTransport`, `SyncWsRead` and `SyncWsWrite` for blocking WebSocket I/O, including complete text and binary message reads.
- Added `WsFrameDecoder` and `WsFrameEncoder` for shared protocol handling across synchronous and asynchronous adapters. Existing `WsRead` and `WsWrite` APIs and behaviour are unchanged.
- Added the `runtime` module with a process-wide Tokio runtime for object storage requests. Applications install their own runtime with `runtime::init_with`, and Lightstream otherwise initialises a default multi-thread runtime on first use.
- Object storage requests from `StorageReader` and `StorageWriter` run on the runtime current on the calling thread, or on the process runtime otherwise. Callers no longer enter a runtime first.
- Added file reads over `http://` and `https://` paths behind the `https` feature. File readers accept these URLs in place of paths and read them through the object storage HTTP backend.
- Added server-side TCP TLS under the `tls` feature. `TcpTransport::accept_tls`, `TcpTableReader::accept_tls` and `TcpTableWriter::accept_tls` accept a caller-supplied `rustls::ServerConfig`.
- Added TLS for the sync WebSocket types under the `tls` feature: `connect_tls` and `accept_tls` on `SyncWebSocketTransport`, `SyncWebSocketTableReader` and `SyncWebSocketTableWriter`. The TLS connection runs through `rustls` without an async runtime, and its halves are the new `SyncTlsReadHalf` and `SyncTlsWriteHalf`.
- Re-exported `rustls` and `rustls_pki_types` under the `tls` feature, for building client and server configurations with the versions Lightstream uses.
- Arrow IPC readers now share categorical dictionaries across record batches within a stream or file.
- Added `FileTableReader::read_batch_into` under the `arena` feature. It reads a row range of a record batch from a file or object straight into the caller's Minarrow `Arena` regions at a row offset, with null mask bit offsets and string offset rebasing. Passing `None` in place of a region skips that column, allowing a table to be assembled from columns held in different files or at different row ranges. Reading several batches or files into the same regions at consecutive offsets builds one table in one allocation through `Table::from_arena`.
- Added `FileTableReader::read_column_ranges` under the `arena` feature. It builds one table from row ranges of columns held in several Arrow IPC files, sizing a single Minarrow `Arena` from the files' metadata and reading each range straight into it. Categorical columns share the longest dictionary of their files without copying it.
- Added `enums::Format` for Arrow IPC, Parquet, CSV and JSON. Use `Format::parse_name` for a format name and `Format::infer` for a file path.
- `StdinTableReader` reads CSV and NDJSON from stdin in addition to Arrow IPC, via `csv`, `ndjson` and `for_format`. Text decoding runs on a dedicated thread.
- `StdoutTableWriter` writes CSV and NDJSON to stdout in addition to Arrow IPC, via `csv`, `ndjson` and `for_format`. 
- The Python binding reads CSV and writes CSV and NDJSON over `stdio:` through these types.
- Parquet support now covers every Minarrow column type with a Parquet equivalent, including null columns, 8 and 16-bit integers, durations, all categorical index widths and empty tables. Parquet files now record the Arrow schema in their footer, as pyarrow and arrow-rs do, and reading a file restores the original column types, time zones and field metadata from it. With the `table_metadata` feature enabled, table metadata is kept when tables are written to and read from both Parquet and Arrow IPC.

### Breaking Changes

- Arrow IPC writers can now send custom metadata with each record batch, through an optional `metadata` argument on `write_table` and the related writer methods. Supporting this and the Parquet changes, the lower-level IPC schema functions now pass schema metadata through, and the Parquet integer and dictionary index codecs are generic over the integer type, replacing the separate 8 and 16-bit functions.
- The accept functions of the transports with a request path return that path before the connection's halves, for example `/prices`: `WebSocketTransport::accept` and `accept_tls`, `SyncWebSocketTransport::accept`, `HttpTransport::accept` and `accept_tls`, and `WebTransport::accept`. The `Transport` trait implementations still return the halves only, because the trait covers transports without a request path.
- With the `large_string` feature enabled, string columns that a file records as large strings, such as those written by Polars, now read as `LargeString`.
- Renamed `TableStreamDecoder` to `TableDecoder`. Decoding is now synchronous, with readers responsible for I/O. `TableDecoder::new` no longer accepts a source. Readers fill `spare_uninit`, commit bytes with `advance` and call `decode_next`, which returns `TableDecodeResult`.
- Moved the `Stream` implementation and `read_keyed` from the decoder to `TableReader`, which owns the `AsyncRead` source.
- Renamed `TableStreamEncoder` to `TableEncoder`.
- Renamed `models::decoders::ipc::table_stream_decoder` to `models::decoders::ipc::table_decoder`.
- Renamed `models::encoders::ipc::table_stream` to `models::encoders::ipc::table_encoder`.
- `ArrowIpcCodec::dicts()` returns `&IpcDictionaries`. The low-level Arrow IPC decoding functions accept `IpcDictionaries` by reference. On Minarrow categorical arrays, use the `dictionary` field to access the shared dictionary and `unique_values()` to read its values.

### Fixed

- Arrow IPC readers resolve dictionaries by schema ID and map indices for duplicate dictionary values to a single category code.
- Corrected the TLS documentation for `WebSocketTableReader` and `WebSocketTableWriter`. Their `connect` methods reject `wss://` URLs with `io::ErrorKind::InvalidInput`. Use `connect_tls` with a caller-supplied `rustls::ClientConfig` for `wss://` connections.
- The Parquet writer no longer panics on null columns or empty tables. Dictionary-encoded columns are now written correctly when a short sequence of values is followed by a long repeated run, which previously caused readers to decode extra values.
- `TableStreamWriter::finish` now writes the Stream protocol end-of-stream marker when no tables have been written. Empty streams previously didn't produce any bytes, which `TableReader` rejected as truncated.

### Maintenance

- Minarrow has been upgraded to 0.20.0.

## v0.8.0 27 Oct 2026

### Enhancements
- Added object storage behind the `aws`, `gcp` and `azure` features. File readers and writers, and the Python `read` and `write` functions, accept object storage URLs in place of paths.
- Supporting the object storage, Lightstream now supports partitioning for its chunked writers, and nested partition directories in the chunked readers.
- Lightstream now includes support for WebAssembly targets.

### Breaking
- Chunked writer constructors now require specifying a `partition` argument as `Option<PartitionType>`.
- The `default_categorical_8` feature flag now pulls in the `Categorical32` enum arm, as per minarrow 0.19.0.

### Maintenance
- Minarrow has been upgraded to 0.19.0. lightstream-py pins minarrow and minarrow-pyo3 at 0.19.0.

## v0.7.1 1 Oct 2026

### Maintenance
- Compatibility with the 2026-09-30 Rust nightly, where `Vec::drain` on custom allocators requires the new `allocator_ext` feature (due to Rust planning to stabilise a lot of the allocator trait in the upcoming stable release).
Therefore, `Vec64` stream buffers now use `Vec64::delete_range` to avoid the feature gate.
- vec64 upgraded to 0.5.3.
- Minarrow upgraded to 0.18.3. The Python package pins minarrow and minarrow-pyo3 at 0.18.3.

## v0.7.0 19 Sep 2026

### Enhancements

- New `decimal` feature forwarding minarrow's `decimal` feature. Decimal32, Decimal64 and Decimal128 columns are supported in Arrow IPC and in Parquet, where they map to the DECIMAL logical type over INT32, INT64 and FIXED_LEN_BYTE_ARRAY.
- Improved Windows + Mac compatibility
- Added Windows + Mac + Python CI
- Parquet writer improvements:
  - The Parquet writer follows the Parquet value layout for nullable columns.
  - Several improvements in categorical, time, and date roundtripping.
  - Files with nulls written by earlier releases do not read back under this release.
  - Replaced packing for Duration and Interval columns with `UnsupportedType`

### Fixed

- The Parquet reader failed with `UnexpectedEof` on files written by pyarrow. It now reads DataPageV1 pages with compressed levels, `RLE` booleans, dictionary-encoded columns of any physical type, and files with several row groups.

### Maintenance
- Minarrow upgraded to 0.18.2 and vec64 0.5.1.
- The Python package pins minarrow and minarrow-pyo3 at 0.18.2.

## 0.6.1

### Changed

- minarrow version bump to 0.17.0, vec64 0.5.0, arrow 59.2.0 and polars 0.55.2.

## 0.6.0

### Changed

- Table writer entry points take `impl Into<TableV>`, so either owned `Table` or zero-copy `TableV`iew passes without a `.into()` conversion at the call site.

### Fixed

- `TableSink` kept only the most recent frame when several tables were admitted before a flush, corrupting streams driven through `Sink::feed` or `send_all`.

## 0.5.0

Initial public release.
