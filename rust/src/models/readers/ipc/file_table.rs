// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # Arrow IPC File Reader - *Heap-backed version*
//!
//! ## Overview
//! Reads Arrow IPC file format into heap memory. Parses the footer,
//! loads schema, dictionaries, and record batch blocks, and exposes batches as
//! `Table` or a `SuperTable` aggregation.
//!
//! Consistent with the Arrow IPC file specification; expects opening/closing magic,
//! footer length, and block tables.
//!
#[cfg(not(feature = "arena"))]
use minarrow::Vec64;
use minarrow::structs::shared_buffer::SharedBuffer;
/// # Which reader?
/// - **Speed**: Prefer the mmap variant [`MmapTableReader`] when zero-copy performance is required -
///   for e.g., the MMAP version can read millions of rows in microseconds, and very large volumes in milliseconds.
/// - **Flexibility**: this standard reader is more flexible as it is not tied to memory-mapped shared memory.
use std::collections::HashSet;
use std::io;
#[cfg(feature = "arena")]
use std::mem::MaybeUninit;
#[cfg(feature = "arena")]
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use flatbuffers::Vector;
use minarrow::{Field, SuperTable, Table};
#[cfg(feature = "arena")]
use minarrow::{Array, ArrowType, Bitmask, FieldArray, NumericArray, StringArray, TextArray};
#[cfg(all(feature = "arena", feature = "decimal"))]
use minarrow::DecimalArray;

use crate::arrow::file::org::apache::arrow::flatbuf as fbf;
use crate::arrow::message::org::apache::arrow::flatbuf as fbm;
use crate::constants::ARROW_MAGIC_NUMBER;
#[cfg(feature = "arena")]
use crate::models::streams::stream_arena::StreamArena;
#[cfg(feature = "arena")]
use crate::models::decoders::ipc::parser::{consume_buffer, data_buffer_count, make_categorical_array, make_numeric_array};
use crate::models::decoders::ipc::parser::{
    IpcDictionaries, convert_fb_field_to_arrow, decode_record_batch, handle_dictionary_batch,
};
use crate::models::decoders::limits::DecodeLimits;
use crate::models::readers::ipc::window::window_table;
use crate::models::readers::object_storage::StorageSource;

/// Footer-declared block entry (i.e., offsets/lengths) for a dictionary or record batch.
#[derive(Debug, Clone)]
struct IPCFileBlock {
    /// Absolute byte offset of the block in the file.
    offset: usize,
    /// Length of the FlatBuffers message metadata segment in bytes.
    meta_bytes: usize,
    /// Length of the data body segment in bytes.
    body_bytes: usize,
}

/// Heap-allocated Arrow file reader.
///
/// # Which reader?
/// - **Speed**: Prefer the mmap variant [`MmapTableReader`](crate::models::readers::ipc::mmap_table::MmapTableReader) when zero-copy performance is required -
///   for e.g., the MMAP version can read millions of rows in microseconds, and very large volumes in milliseconds.
/// - **Flexibility**: this standard reader is more flexible as it is not tied to memory-mapped
///   shared memory.
#[derive(Clone)]
pub struct FileTableReader {
    /// Storage handle shared across the reader's lifetime. All block
    /// reads go through positional reads on this handle: `pread`/`seek_read`
    /// for a local file and one ranged request per read for an object.
    /// Opening once amortises across the footer parse, every dictionary
    /// block, and every record batch read.
    source: Arc<StorageSource>,
    /// Arrow schema fields from the file footer
    schema: Vec<Arc<Field>>,
    /// Footer-declared dictionary block table
    dict_blocks: Vec<IPCFileBlock>,
    /// Footer-declared record batch block table
    record_blocks: Vec<IPCFileBlock>,
    /// Shared dictionaries and column-to-dictionary ID mappings.
    dictionaries: IpcDictionaries,
    /// Single long-lived backing for every block read. Each `read_batch`
    /// reserves a region in the arena and hands the resulting
    /// `SharedBuffer` window to the decoder. While outstanding windows
    /// exist the arena cannot reset; once they drop, `recycle_if_free`
    /// returns the write position to zero without freeing the backing,
    /// so a sequential scan that drops each batch before reading the
    /// next reuses one committed region for the whole file.
    /// Mutex serialises arena writes; reads are independent.
    #[cfg(feature = "arena")]
    block_arena: Arc<std::sync::Mutex<StreamArena>>,
}

impl FileTableReader {
    /// Open an Arrow IPC file into heap memory and parse footer/schema/block tables.
    ///
    /// `path` is a local file path or, with the `object_storage` feature, an
    /// object URL. An object is read with ranged requests for the footer and
    /// for each block as it is read.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let source = StorageSource::open(path)?;
        let file_len = source.len()? as usize;

        if file_len < 12 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "file too small for Arrow",
            ));
        }

        // Read only the trailing 10 bytes: footer_len (4) + closing magic (6).
        let mut tail = [0u8; 10];
        source.read_at(&mut tail, (file_len - 10) as u64)?;

        if &tail[4..] != ARROW_MAGIC_NUMBER {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing closing magic",
            ));
        }

        let footer_len = u32::from_le_bytes(tail[..4].try_into().unwrap()) as usize;
        // The declared footer length is untrusted file data, so the
        // subtraction is checked rather than allowed to wrap.
        let footer_start = (file_len - 10).checked_sub(footer_len).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "footer length exceeds file size",
            )
        })?;
        if footer_start < 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "footer out of bounds",
            ));
        }

        // Read just the footer
        let mut footer_buf = vec![0u8; footer_len];
        source.read_at(&mut footer_buf, footer_start as u64)?;

        let footer_msg = flatbuffers::root::<fbf::Footer>(&footer_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad footer: {e}")))?;

        let fb_schema = footer_msg
            .schema()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "footer missing schema"))?;
        let fb_fields = fb_schema.fields().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "footer schema missing fields")
        })?;
        let mut fields = Vec::with_capacity(fb_fields.len());
        let mut column_ids = Vec::with_capacity(fb_fields.len());
        for i in 0..fb_fields.len() {
            let fb_field = fb_fields.get(i);
            let f = convert_fb_field_to_arrow(&fb_field)?;
            fields.push(Arc::new(f));
            column_ids.push(fb_field.dictionary().map(|encoding| encoding.id()));
        }
        let mut dictionaries = IpcDictionaries::default();
        let schema_fields: Vec<Field> = fields.iter().map(|f| f.as_ref().clone()).collect();
        dictionaries.declare_columns(&schema_fields, column_ids)?;

        let dict_blocks = footer_msg
            .dictionaries()
            .unwrap_or_else(|| unsafe { Vector::new(&[], 0) })
            .iter()
            .map(|b| IPCFileBlock {
                offset: b.offset() as usize,
                meta_bytes: b.metaDataLength() as usize,
                body_bytes: b.bodyLength() as usize,
            })
            .collect::<Vec<_>>();

        let record_blocks = footer_msg
            .recordBatches()
            .unwrap_or_else(|| unsafe { Vector::new(&[], 0) })
            .iter()
            .map(|b| IPCFileBlock {
                offset: b.offset() as usize,
                meta_bytes: b.metaDataLength() as usize,
                body_bytes: b.bodyLength() as usize,
            })
            .collect::<Vec<_>>();

        // Footer block entries are untrusted file data. Reject any block
        // whose range falls outside the file before it can drive an
        // out-of-range slice or reservation.
        for blk in dict_blocks.iter().chain(record_blocks.iter()) {
            let end = blk
                .offset
                .checked_add(blk.meta_bytes)
                .and_then(|v| v.checked_add(blk.body_bytes));
            match end {
                Some(end) if blk.offset >= 8 && end <= file_len => {}
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "footer block out of bounds",
                    ));
                }
            }
        }

        // Size the arena to the largest declared block. The recycling in
        // `read_block` means one block is resident at a time on the
        // sequential path, so this bounds the backing to a small
        // allocator-serviced buffer rather than a large reservation.
        #[cfg(feature = "arena")]
        let arena_capacity = dict_blocks
            .iter()
            .chain(record_blocks.iter())
            .map(|b| b.meta_bytes + b.body_bytes)
            .max()
            .unwrap_or(0);

        let mut rdr = Self {
            source: Arc::new(source),
            schema: fields,
            dict_blocks,
            record_blocks,
            dictionaries,
            #[cfg(feature = "arena")]
            block_arena: Arc::new(std::sync::Mutex::new(StreamArena::with_capacity(
                arena_capacity,
            ))),
        };

        rdr.load_all_dictionaries()?;
        Ok(rdr)
    }

    /// Return the parsed schema fields
    #[inline]
    pub fn schema(&self) -> &[Arc<Field>] {
        &self.schema
    }

    /// Return the number of record batches in the file
    #[inline]
    pub fn num_batches(&self) -> usize {
        self.record_blocks.len()
    }

    /// Read the `idx`th record batch as a `Table`
    pub fn read_batch(&self, idx: usize) -> io::Result<Table> {
        let blk = self
            .record_blocks
            .get(idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "batch idx OOB"))?;
        self.parse_batch_block(blk, None)
    }

    /// Read the `idx`th record batch, materialising only the named columns.
    ///
    /// Column names must match schema field names. Returns an error if any
    /// name is not found. The returned Table contains only the projected
    /// columns, in schema order.
    pub fn read_batch_cols(&self, idx: usize, columns: &[&str]) -> io::Result<Table> {
        let blk = self
            .record_blocks
            .get(idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "batch idx OOB"))?;
        let projection = self.resolve_column_indices(columns)?;
        self.parse_batch_block(blk, Some(&projection))
    }

    /// Read the row window `[row_offset, row_offset + rows)` of record
    /// batch `idx` as a standalone `Table`.
    ///
    /// The block is read from disk once and the window's column buffers
    /// view it zero-copy through its shared backing. String columns
    /// rewrite their small offsets strip against the window base, which
    /// is the only data written. `row_offset` must be a multiple of 512
    /// rows so bit-packed buffers cut on 64-byte boundaries.
    pub fn read_batch_window(
        &self,
        idx: usize,
        row_offset: usize,
        rows: usize,
    ) -> io::Result<Table> {
        let table = self.read_batch(idx)?;
        window_table(&table, row_offset, rows)
    }

    /// Read record batch `idx` as row windows sized towards `target_bytes`
    /// each, returned as a `SuperTable` of standalone (smaller) batch tables.
    ///
    /// See [`Self::batch_windows`] for how the row count is derived and
    /// why a window can exceed the target. A batch that already fits
    /// yields one window sharing the batch's buffers.
    pub fn read_batch_windows(&self, idx: usize, target_bytes: usize) -> io::Result<SuperTable> {
        let mut batches = Vec::new();
        for window in self.batch_windows(idx, target_bytes)? {
            batches.push(Arc::new(window?));
        }
        Ok(SuperTable::from_batches(batches, None))
    }

    /// Iterate record batch `idx` as row windows sized towards
    /// `target_bytes` each. As [`Self::read_batch_windows`] without
    /// collecting, so a streaming consumer holds one window at a time
    /// over the batch's single block buffer.
    ///
    /// The row count derives from the batch's average bytes per row
    /// (`body_bytes / rows`), so `target_bytes` is a target rather than a
    /// hard ceiling. A window exceeds it in two cases:
    ///     1. The window row count is rounded to a 512-row boundary purposely
    ///     so bit-packed and fixed-width buffers cut on 64-byte boundaries,
    ///     with a floor of 512 rows including when a single 512-row block is larger
    ///     than `target_bytes`. The 64-bytes is to uphold SIMD compatiblity for
    ///     any calculations that may need to take place on the Arrow data buffers.
    ///     2. Variable-width columns deviate from the average, so a window denser
    ///     than the batch mean carries more than the average row size implies.
    pub fn batch_windows(
        &self,
        idx: usize,
        target_bytes: usize,
    ) -> io::Result<impl Iterator<Item = io::Result<Table>> + '_> {
        let blk = self
            .record_blocks
            .get(idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "batch idx OOB"))?;
        let body_bytes = blk.body_bytes;
        let table = self.parse_batch_block(blk, None)?;
        let rows = table.n_rows;
        let per_row = (body_bytes / rows.max(1)).max(1);
        let stride = ((target_bytes / per_row) & !511).max(512).min(rows.max(1));
        Ok((0..rows.max(1))
            .step_by(stride)
            .map(move |off| window_table(&table, off, stride.min(rows - off))))
    }

    /// Read every record batch into a `SuperTable` whose batches retain
    /// the file's chunking. Each `Arc<Table>` references the file
    /// reader's owned per-batch buffers; total resident memory is the
    /// sum of every batch's columns.
    ///
    /// For files larger than RAM consider [`MmapTableReader::load_batched`](crate::models::readers::ipc::mmap_table::MmapTableReader::load_batched)
    /// which holds Arc references into the mmap region instead of
    /// owning the underlying bytes.
    pub fn load_batched(&self, name_override: Option<String>) -> io::Result<SuperTable> {
        let mut batches = Vec::with_capacity(self.record_blocks.len());
        for blk in &self.record_blocks {
            batches.push(Arc::new(self.parse_batch_block(blk, None)?));
        }
        Ok(SuperTable::from_batches(batches, name_override))
    }

    /// As [`Self::load_batched`] but materialising only the named
    /// columns from every batch. The resulting `SuperTable` carries
    /// chunks whose `cols` contain just the projection.
    pub fn load_batched_cols(
        &self,
        columns: &[&str],
        name_override: Option<String>,
    ) -> io::Result<SuperTable> {
        let projection = self.resolve_column_indices(columns)?;
        let mut batches = Vec::with_capacity(self.record_blocks.len());
        for blk in &self.record_blocks {
            batches.push(Arc::new(self.parse_batch_block(blk, Some(&projection))?));
        }
        Ok(SuperTable::from_batches(batches, name_override))
    }

    /// Read every record batch and consolidate into a single contiguous
    /// `Table`. Equivalent to `load_batched(None).consolidate()`.
    ///
    /// Consolidation copies every chunk into one contiguous buffer per
    /// column, so this requires that the resulting Table fits in RAM.
    /// For larger-than-memory files use [`Self::load_batched`] or the
    /// per-batch `read_batch[_cols]` family instead.
    pub fn load_table(&self) -> io::Result<Table> {
        use minarrow::Consolidate;
        Ok(self.load_batched(None)?.consolidate())
    }

    /// As [`Self::load_table`] but reading only the named columns. The
    /// consolidated Table contains just the projection.
    pub fn load_table_cols(&self, columns: &[&str]) -> io::Result<Table> {
        use minarrow::Consolidate;
        Ok(self.load_batched_cols(columns, None)?.consolidate())
    }

    /// Reads the IPC block for record batch `idx` into `arena` and decodes it.
    ///
    /// The block is read directly from the file or object into spare arena
    /// capacity. Uncompressed buffers can be shared with the returned table.
    /// Compressed buffers are decompressed into separate storage.
    ///
    /// Calls on the same or different readers can reuse the arena. When spare
    /// capacity is insufficient, the arena can reuse its allocation if the
    /// block fits and no shared views remain. Otherwise it allocates a new
    /// buffer. Outstanding views retain their original backing storage.
    #[cfg(feature = "arena")]
    pub fn read_batch_into(&self, idx: usize, arena: &mut StreamArena) -> io::Result<Table> {
        let blk = self
            .record_blocks
            .get(idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "batch idx OOB"))?;
        let shared = self.read_block_into(blk, arena)?;
        self.decode_block(blk, shared, None)
    }

    /// Assembles a table from column ranges in Arrow IPC files or objects.
    ///
    /// Each entry in `columns` corresponds to a field in `fields` and contains
    /// an ordered list of `(reader, column_index, row_range)` tuples. Column
    /// indices are zero-based and row ranges are half-open. Each source must
    /// contain exactly one uncompressed record batch.
    ///
    /// Each output buffer has its own `StreamArena`. The resulting arrays
    /// share those buffers. Validity bitmaps and boolean values support
    /// arbitrary bit offsets, and string offsets are rebased to the output
    /// value buffer.
    ///
    /// Each categorical column shares its largest source dictionary. The caller
    /// must ensure that every source dictionary is a prefix of that dictionary
    /// so that category codes retain their meanings.
    ///
    /// # Errors
    ///
    /// Returns `ErrorKind::InvalidInput` for mismatched field and column counts,
    /// unequal output column lengths, invalid source column indices or row
    /// ranges, source types that differ from the output field types, or sources
    /// that do not contain exactly one record batch.
    ///
    /// Returns `ErrorKind::Unsupported` for compressed batches, incompatible
    /// batch layouts (each non-Null column requires a validity buffer slot),
    /// or fixed-width buffers whose lengths do not match a supported width of
    /// 1, 2, 4, 8, or 16 bytes per value.
    #[cfg(feature = "arena")]
    pub fn read_column_ranges(
        name: impl Into<String>,
        fields: &[Field],
        columns: &[Vec<(&FileTableReader, usize, Range<usize>)>],
    ) -> io::Result<Table> {
        let invalid_input = |reason: String| io::Error::new(io::ErrorKind::InvalidInput, reason);
        let invalid_data = |reason: &str| io::Error::new(io::ErrorKind::InvalidData, reason.to_string());
        let unsupported = |reason: String| io::Error::new(io::ErrorKind::Unsupported, reason);
        if fields.len() != columns.len() {
            return Err(invalid_input(format!("{} column piece lists for {} fields", columns.len(), fields.len())));
        }
        let n_rows: usize = columns.first().map_or(0, |pieces| pieces.iter().map(|(_, _, rows)| rows.len()).sum());

        // Cache record batch metadata once per reader.
        let mut metas: Vec<(&FileTableReader, Vec<u8>)> = Vec::new();
        for (reader, _, _) in columns.iter().flatten() {
            if metas.iter().any(|(seen, _)| std::ptr::eq(*seen, *reader)) {
                continue;
            }
            let [blk] = reader.record_blocks.as_slice() else {
                return Err(invalid_input(format!("a file of {} record batches", reader.record_blocks.len())));
            };
            let mut meta = vec![0u8; blk.meta_bytes];
            reader.source.read_at(&mut meta, blk.offset as u64)?;
            metas.push((*reader, meta));
        }

        let mut cols = Vec::with_capacity(fields.len());
        for (field, pieces) in fields.iter().zip(columns) {
            if pieces.iter().map(|(_, _, rows)| rows.len()).sum::<usize>() != n_rows {
                return Err(invalid_input(format!("column '{}' differs in row count", field.name)));
            }

            // Resolve source buffers to absolute offsets and lengths. Each
            // non-Null column has a validity slot followed by its data slots.
            let mut located = Vec::with_capacity(pieces.len());
            let mut nullable = field.nullable;
            for (reader, column, rows) in pieces {
                let source = reader.schema.get(*column).ok_or_else(|| {
                    invalid_input(format!("a piece of '{}' reads a column the file does not hold", field.name))
                })?;
                if source.dtype != field.dtype {
                    return Err(invalid_input(format!("a file column of '{}' is of type {:?}", field.name, source.dtype)));
                }
                nullable |= source.nullable;
                let (_, meta) = metas.iter().find(|(seen, _)| std::ptr::eq(*seen, *reader)).expect("read above");
                let message = flatbuffers::root::<fbm::Message>(Self::parse_frame_header(meta)?)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad record msg: {e}")))?;
                let rec = message.header_as_record_batch().ok_or_else(|| invalid_data("expected RecordBatch header"))?;
                if rec.compression().is_some() {
                    return Err(unsupported("compressed record batches are not read in ranges".to_string()));
                }
                let nodes = rec.nodes().ok_or_else(|| invalid_data("no nodes"))?;
                let buffers = rec.buffers().ok_or_else(|| invalid_data("no buffers"))?;
                let expected: usize = reader
                    .schema
                    .iter()
                    .filter(|field| field.dtype != ArrowType::Null)
                    .map(|field| 1 + data_buffer_count(&field.dtype))
                    .sum();
                if nodes.len() != reader.schema.len() || buffers.len() != expected {
                    return Err(unsupported(format!("a record batch of '{}' without a null mask buffer for every column", field.name)));
                }
                let batch_rows = usize::try_from(rec.length()).map_err(|_| invalid_data("negative row count"))?;
                if rows.start > rows.end || rows.end > batch_rows {
                    return Err(invalid_input(format!("a piece of '{}' reads rows {rows:?} outside its batch", field.name)));
                }
                let blk = &reader.record_blocks[0];
                let (body_start, body_len) = (blk.offset + blk.meta_bytes, blk.body_bytes);
                let mut buffer_idx = 0;
                let mut slots = Vec::new();
                for (index, file_field) in reader.schema.iter().enumerate().filter(|(_, f)| f.dtype != ArrowType::Null) {
                    let count = 1 + data_buffer_count(&file_field.dtype);
                    if index != *column {
                        buffer_idx += count;
                        continue;
                    }
                    for _ in 0..count {
                        let (offset, len) = consume_buffer(&buffers, &mut buffer_idx, body_start, body_len, &file_field.name, None)?;
                        slots.push((offset as u64, len));
                    }
                    break;
                }
                located.push((batch_rows, nodes.get(*column).null_count() as usize, slots));
            }
            if field.dtype == ArrowType::Null {
                cols.push(FieldArray::new(field.clone(), Array::Null));
                continue;
            }

            // Concatenate validity or boolean bits at their output row offsets.
            let write_bits = |buffer: usize, with_nulls: bool| -> io::Result<Bitmask> {
                let bytes = n_rows.div_ceil(8);
                let mut arena = StreamArena::with_capacity(bytes);
                let spare = &mut arena.spare_uninit()[..bytes];
                spare.fill(MaybeUninit::new(0));
                // SAFETY: The slice contains only initialized bytes and is exclusively borrowed.
                let target = unsafe { &mut *(spare as *mut [MaybeUninit<u8>] as *mut [u8]) };
                let mut at = 0;
                for ((reader, _, rows), (_, null_count, slots)) in pieces.iter().zip(&located) {
                    let (offset, len) = slots[buffer];
                    if with_nulls && (*null_count == 0 || len == 0) {
                        // SAFETY: `target` holds `n_rows.div_ceil(8)` bytes and is
                        // accessed exclusively through the bitmask during this call.
                        unsafe { Bitmask::from_unsafe_mut(target.as_mut_ptr(), n_rows) }
                            .set_range(at, at + rows.len(), true);
                    } else {
                        reader.read_bits_into(target, offset, rows.start, at, rows.len())?;
                    }
                    at += rows.len();
                }
                // SAFETY: The initial fill initialized all `bytes` bytes.
                unsafe { arena.advance(bytes) };
                Ok(Bitmask::new(minarrow::Buffer::from_shared(arena.window(0, bytes)), n_rows))
            };
            let has_nulls = located.iter().any(|(_, null_count, _)| *null_count > 0);
            let null_mask = match nullable && has_nulls {
                true => Some(write_bits(0, true)?),
                false => None,
            };

            // Derive the value width from the first nonempty range's source buffer.
            let write_values = || -> io::Result<SharedBuffer> {
                let width = match pieces.iter().zip(&located).find(|((_, _, rows), _)| !rows.is_empty()) {
                    Some((_, (batch_rows, _, slots))) => {
                        let len = slots[1].1;
                        let width = len / batch_rows;
                        if len % batch_rows != 0 || !matches!(width, 1 | 2 | 4 | 8 | 16) {
                            return Err(unsupported(format!(
                                "column '{}' of type {:?} is not read in ranges",
                                field.name, field.dtype
                            )));
                        }
                        width
                    }
                    None => 0,
                };
                let bytes = n_rows * width;
                let mut arena = StreamArena::with_capacity(bytes);
                let spare = arena.spare_uninit();
                let mut written = 0;
                for ((reader, _, rows), (_, _, slots)) in pieces.iter().zip(&located) {
                    let len = rows.len() * width;
                    reader.source.read_at_uninit(&mut spare[written..written + len], slots[1].0 + (rows.start * width) as u64)?;
                    written += len;
                }
                // SAFETY: The successful reads initialized all `bytes` bytes.
                unsafe { arena.advance(bytes) };
                Ok(arena.window(0, bytes))
            };

            let array = match &field.dtype {
                ArrowType::Boolean => {
                    Array::BooleanArray(Arc::new(minarrow::BooleanArray::new(write_bits(1, false)?, null_mask)))
                }
                ArrowType::String | ArrowType::LargeString => {
                    let width = if field.dtype == ArrowType::String { 4 } else { 8 };
                    // Rebase each range's offsets by the bytes already assigned
                    // to preceding ranges in the output value buffer.
                    let bytes = (n_rows + 1) * width;
                    let mut offsets = StreamArena::with_capacity(bytes);
                    let spare = offsets.spare_uninit();
                    spare[..width].fill(MaybeUninit::new(0));
                    let mut values = Vec::with_capacity(pieces.len());
                    let (mut at, mut target_base) = (1, 0usize);
                    for ((reader, _, rows), (_, _, slots)) in pieces.iter().zip(&located) {
                        let (source_offsets, data_offset) = (slots[1].0, slots[2].0);
                        let mut first = [0u8; 8];
                        reader.source.read_at(&mut first[..width], source_offsets + (rows.start * width) as u64)?;
                        let source_base = u64::from_le_bytes(first) as usize;
                        let piece = &mut spare[at * width..(at + rows.len()) * width];
                        reader.source.read_at_uninit(piece, source_offsets + ((rows.start + 1) * width) as u64)?;
                        // SAFETY: The read initialized `piece`, which holds one
                        // offset per row and starts at a multiple of the offset
                        // width in a 64-byte-aligned allocation.
                        let source_end = match width {
                            4 => {
                                let slots = unsafe { std::slice::from_raw_parts_mut(piece.as_mut_ptr() as *mut u32, rows.len()) };
                                let end = slots.last().map_or(source_base, |end| *end as usize);
                                for offset in slots.iter_mut() {
                                    *offset = (*offset as usize - source_base + target_base) as u32;
                                }
                                end
                            }
                            _ => {
                                let slots = unsafe { std::slice::from_raw_parts_mut(piece.as_mut_ptr() as *mut u64, rows.len()) };
                                let end = slots.last().map_or(source_base, |end| *end as usize);
                                for offset in slots.iter_mut() {
                                    *offset = (*offset as usize - source_base + target_base) as u64;
                                }
                                end
                            }
                        };
                        if source_end < source_base {
                            return Err(invalid_data("string offsets decrease"));
                        }
                        values.push((*reader, data_offset, source_base, source_end - source_base));
                        target_base += source_end - source_base;
                        at += rows.len();
                    }
                    // SAFETY: The initial fill and successful reads initialized
                    // all `bytes` bytes of the offset buffer.
                    unsafe { offsets.advance(bytes) };

                    let mut data = StreamArena::with_capacity(target_base);
                    let spare = data.spare_uninit();
                    let mut written = 0;
                    for (reader, offset, source_base, len) in values {
                        reader.source.read_at_uninit(&mut spare[written..written + len], offset + source_base as u64)?;
                        written += len;
                    }
                    // SAFETY: The successful reads initialized the first `written` bytes.
                    unsafe { data.advance(written) };
                    let (data, offsets) = (data.window(0, written), offsets.window(0, bytes));
                    match width {
                        4 => Array::TextArray(TextArray::String32(Arc::new(StringArray::new(
                            minarrow::Buffer::from_shared(data),
                            null_mask,
                            minarrow::Buffer::from_shared(offsets),
                        )))),
                        _ => Array::TextArray(TextArray::String64(Arc::new(StringArray::new(
                            minarrow::Buffer::from_shared(data),
                            null_mask,
                            minarrow::Buffer::from_shared(offsets),
                        )))),
                    }
                }
                ArrowType::Dictionary(index_type) => {
                    // Reuse the largest dictionary with the original category codes.
                    let dictionary = pieces
                        .iter()
                        .filter_map(|(reader, column, _)| reader.dictionaries.get(reader.dictionaries.column_id(*column)?))
                        .max_by_key(|dictionary| dictionary.len())
                        .ok_or_else(|| invalid_data("a categorical column without a dictionary"))?;
                    make_categorical_array(index_type, write_values()?, dictionary, None, null_mask)?
                }
                #[cfg(feature = "decimal")]
                ArrowType::Decimal32(precision, scale) => Array::NumericArray(NumericArray::Decimal32(Arc::new(DecimalArray {
                    data: minarrow::Buffer::from_shared(write_values()?),
                    null_mask,
                    precision: *precision,
                    scale: *scale,
                }))),
                #[cfg(feature = "decimal")]
                ArrowType::Decimal64(precision, scale) => Array::NumericArray(NumericArray::Decimal64(Arc::new(DecimalArray {
                    data: minarrow::Buffer::from_shared(write_values()?),
                    null_mask,
                    precision: *precision,
                    scale: *scale,
                }))),
                #[cfg(feature = "decimal")]
                ArrowType::Decimal128(precision, scale) => Array::NumericArray(NumericArray::Decimal128(Arc::new(DecimalArray {
                    data: minarrow::Buffer::from_shared(write_values()?),
                    null_mask,
                    precision: *precision,
                    scale: *scale,
                }))),
                dtype => make_numeric_array(dtype, write_values()?, null_mask)?,
            };
            cols.push(FieldArray::new(Field { nullable, ..field.clone() }, array));
        }
        Ok(Table::new(name.into(), Some(cols)))
    }

    /// Copies `count` bits from source bit `from` to bit `at` in `target`.
    ///
    /// `offset` is the absolute byte offset of the source bitmap. Reads use
    /// fixed-size stack chunks. Full destination bytes are written directly,
    /// and partial bytes are updated bitwise to preserve adjacent bits.
    #[cfg(feature = "arena")]
    fn read_bits_into(&self, target: &mut [u8], offset: u64, from: usize, at: usize, count: usize) -> io::Result<()> {
        let mut chunk = [0u8; BIT_CHUNK_BYTES];
        // Reads the source bytes holding bits `bit..bit + bits`, and returns
        // them with the window's offset in the first byte
        let read_window = |chunk: &mut [u8], bit: usize, bits: usize| -> io::Result<(usize, usize)> {
            let bytes = (bit % 8 + bits).div_ceil(8);
            self.source.read_at(&mut chunk[..bytes], offset + (bit / 8) as u64)?;
            Ok((bytes, bit % 8))
        };
        if target.len() < (at + count).div_ceil(8) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "a bit buffer is too small"));
        }

        // Bits up to the first whole destination byte, and the bits after the
        // last one
        let head = ((8 - at % 8) % 8).min(count);
        let whole = (count - head) / 8 * 8;
        let tail = count - head - whole;

        // Whole destination bytes, in chunks that leave room for a shifted
        // window's extra source byte
        let first_byte = (at + head) / 8;
        let mut done = 0;
        while done < whole {
            let bits = (whole - done).min((BIT_CHUNK_BYTES - 1) * 8);
            let (bytes, shift) = read_window(&mut chunk, from + head + done, bits)?;
            let bytes_out = &mut target[first_byte + done / 8..first_byte + (done + bits) / 8];
            for (byte, value) in bytes_out.iter_mut().zip(Bitmask::window_bytes(&chunk[..bytes], shift, bits)) {
                *byte = value;
            }
            done += bits;
        }

        // SAFETY: The length check covers the requested bits, and the bitmask
        // has exclusive access to `target` until it is dropped.
        let mut bits = unsafe { Bitmask::from_unsafe_mut(target.as_mut_ptr(), at + count) };
        for (start, len) in [(0, head), (head + whole, tail)] {
            if len == 0 {
                continue;
            }
            let (bytes, shift) = read_window(&mut chunk, from + start, len)?;
            let window = Bitmask::window_bytes(&chunk[..bytes], shift, len).next().unwrap_or(0);
            for i in 0..len {
                bits.set(at + start + i, (window >> i) & 1 == 1);
            }
        }
        Ok(())
    }

    /// Read a block from disk and return a `SharedBuffer` over its bytes.
    ///
    /// With the `arena` feature the block is read into the reader's
    /// shared `StreamArena` and a window over the just-written region
    /// is returned. Without the feature a fresh 64-byte aligned `Vec64`
    /// is allocated per call. Both paths use positional I/O on the
    /// reader's shared `Arc<StorageSource>` so concurrent block reads do
    /// not need `&mut self` and the file or object is opened only once per
    /// reader.
    #[cfg(feature = "arena")]
    fn read_block(&self, blk: &IPCFileBlock) -> io::Result<SharedBuffer> {
        let mut arena = self.block_arena.lock().unwrap();
        // Rewind over the previous block once its windows have dropped,
        // so the read lands on already-committed pages instead of
        // faulting fresh ones for every block.
        arena.recycle_if_free();
        self.read_block_into(blk, &mut arena)
    }

    /// Reads an IPC block into `arena` and returns a shared view of its bytes.
    #[cfg(feature = "arena")]
    fn read_block_into(&self, blk: &IPCFileBlock, arena: &mut StreamArena) -> io::Result<SharedBuffer> {
        let total = blk.meta_bytes + blk.body_bytes;
        arena.ensure_capacity(total);
        let start = arena.write_pos();
        let spare = arena.spare_uninit();
        self.source.read_at_uninit(&mut spare[..total], blk.offset as u64)?;
        // SAFETY: `read_at_uninit` initialized all `total` bytes before returning.
        unsafe { arena.advance(total) };
        let shared = arena.window(start, total);
        arena.align();
        Ok(shared)
    }

    #[cfg(not(feature = "arena"))]
    fn read_block(&self, blk: &IPCFileBlock) -> io::Result<SharedBuffer> {
        let total = blk.meta_bytes + blk.body_bytes;
        let mut buf = Vec64::with_capacity(total);
        // SAFETY: `total` equals `buf.capacity()` and `read_at` is the
        // read_exact_at-style wrapper above: it either fills every byte
        // we just exposed via `set_len` or returns Err, in which case
        // `buf` is dropped without anyone observing the uninitialised
        // tail.
        unsafe {
            buf.set_len(total);
        }
        self.source.read_at(&mut buf, blk.offset as u64)?;
        Ok(SharedBuffer::from_vec64(buf))
    }

    /// Parse the IPC frame header from a block buffer, returning the
    /// metadata slice. Validates the continuation marker.
    fn parse_frame_header(buf: &[u8]) -> io::Result<&[u8]> {
        if buf.len() < 8 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "block too short",
            ));
        }
        let cont = u32::from_le_bytes(buf[..4].try_into().unwrap());
        if cont != 0xFFFF_FFFF {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad continuation marker: {cont:#X}"),
            ));
        }
        let meta_len = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        let end = 8 + meta_len;
        if end > buf.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "metadata OOB"));
        }
        Ok(&buf[8..end])
    }

    /// Decodes the dictionary batches listed in the footer.
    fn load_all_dictionaries(&mut self) -> io::Result<()> {
        let mut dictionaries = std::mem::take(&mut self.dictionaries);
        for blk in &self.dict_blocks {
            let shared = self.read_block(blk)?;
            let meta = Self::parse_frame_header(shared.as_slice())?;
            let fb_msg = flatbuffers::root::<fbm::Message>(meta).map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad dict msg: {e}"))
            })?;
            let dict_batch = fb_msg.header_as_dictionary_batch().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "expected DictionaryBatch")
            })?;
            let body = &shared.as_slice()[blk.meta_bytes..blk.meta_bytes + blk.body_bytes];
            handle_dictionary_batch(&dict_batch, body, &mut dictionaries, DecodeLimits::default())?;
        }
        self.dictionaries = dictionaries;
        Ok(())
    }

    /// Resolve column names to their schema indices, erroring on unknown names.
    fn resolve_column_indices(&self, columns: &[&str]) -> io::Result<HashSet<usize>> {
        let mut indices = HashSet::with_capacity(columns.len());
        for name in columns {
            let idx = self
                .schema
                .iter()
                .position(|f| f.name == *name)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("column '{}' not found in schema", name),
                    )
                })?;
            indices.insert(idx);
        }
        Ok(indices)
    }

    /// Parse a record batch block by reading it from disk on demand.
    /// When `projection` is `Some`, only the specified columns are materialised.
    fn parse_batch_block(
        &self,
        blk: &IPCFileBlock,
        projection: Option<&HashSet<usize>>,
    ) -> io::Result<Table> {
        let shared = self.read_block(blk)?;
        self.decode_block(blk, shared, projection)
    }

    /// Decodes a record batch from an IPC block already in memory.
    fn decode_block(
        &self,
        blk: &IPCFileBlock,
        shared: SharedBuffer,
        projection: Option<&HashSet<usize>>,
    ) -> io::Result<Table> {
        let body_offset = blk.meta_bytes;
        let body_len = blk.body_bytes;
        let fields: Vec<_> = self.schema.iter().map(|a| a.as_ref().clone()).collect();
        let meta = Self::parse_frame_header(shared.as_slice())?;
        let fb_msg = flatbuffers::root::<fbm::Message>(meta).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("bad record msg: {e}"))
        })?;
        let rec = fb_msg.header_as_record_batch().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "expected RecordBatch header")
        })?;

        // Compressed bodies are handled inside decode_record_batch, which
        // decompresses per buffer and corrects the buffer offsets.
        let (table, _) = decode_record_batch(
            &rec,
            &fields,
            &self.dictionaries,
            shared.clone(),
            body_offset,
            body_len,
            projection,
            DecodeLimits::default(),
        )?;
        Ok(table)
    }
}

/// Size of the stack chunks that null masks and boolean values are read
/// through.
#[cfg(feature = "arena")]
const BIT_CHUNK_BYTES: usize = 4096;

#[cfg(test)]
mod tests {
    #[cfg(feature = "arena")]
    use std::ops::Range;

    use minarrow::{
        Array, Field, FieldArray, NumericArray, Table, TextArray, Vec64, arr_f64, arr_i32,
        arr_str32,
    };
    use tempfile::NamedTempFile;
    use tracing::debug;

    use crate::{
        models::readers::ipc::file_table::FileTableReader,
        models::writers::ipc::table::write_tables_to_file,
        test_helpers::{make_all_types_table, write_test_table_to_file},
    };

    #[tokio::test]
    async fn test_single_batch_roundtrip_heap() {
        let table = make_all_types_table();
        let temp = write_test_table_to_file(&[table.clone()]).await;
        let rdr = FileTableReader::open(&temp.path()).unwrap();
        assert_eq!(rdr.num_batches(), 1);
        let table2 = rdr.read_batch(0).unwrap();

        assert_eq!(table2.n_rows, 4);
        assert_eq!(table2.cols.len(), table.cols.len());

        println!("TABLE {:?}\n", &table2);

        // Int32 col: sum, buffer type
        match &table2.cols[0].array {
            Array::NumericArray(NumericArray::Int32(arr)) => {
                let s: i32 = arr.data.as_ref().iter().sum();
                assert_eq!(s, 10);
                // Check if buffer is shared (will be true if data is 64-byte aligned in file)
                // If not aligned, minarrow will clone for safety
                if arr.data.is_shared() {
                    debug!("Int32 buffer is shared (zero-copy)");
                } else {
                    debug!("Int32 buffer was cloned (not 64-byte aligned in file)");
                }
            }
            _ => panic!("wrong type"),
        }
        // Float64 col: value and buffer type
        match &table2.cols[5].array {
            Array::NumericArray(NumericArray::Float64(arr)) => {
                let vals: Vec<_> = arr.data.as_ref().iter().cloned().collect();
                assert_eq!(vals, vec![1.1, 2.2, 3.3, 4.4]);
                // Check if buffer is shared (will be true if data is 64-byte aligned in file)
                // If not aligned, minarrow will clone for safety
                if arr.data.is_shared() {
                    debug!("Float64 buffer is shared (zero-copy)");
                } else {
                    debug!("Float64 buffer was cloned (not 64-byte aligned in file)");
                }
            }
            _ => panic!("wrong type"),
        }
        // Check at least one string, bool, all others present
        let mut seen_string = false;
        let mut seen_bool = false;
        let mut any_shared = false;
        for arr in &table2.cols {
            match &arr.array {
                Array::TextArray(TextArray::String32(a)) => {
                    seen_string = true;
                    if a.data.is_shared() {
                        debug!("String32 data buffer is shared (zero-copy)");
                        any_shared = true;
                    } else {
                        debug!("String32 data buffer was cloned (not 64-byte aligned in file)");
                    }
                }
                Array::BooleanArray(a) => {
                    seen_bool = true;
                    if a.data.bits.is_shared() {
                        debug!("Boolean bits buffer is shared (zero-copy)");
                        any_shared = true;
                    } else {
                        debug!("Boolean bits buffer was cloned (not 64-byte aligned in file)");
                    }
                }
                _ => {}
            }
        }
        assert!(
            seen_string && seen_bool,
            "String32 and Bool must be present"
        );
        debug!("Any buffers shared: {}", any_shared);
        drop(rdr);
        drop(temp);
    }

    #[tokio::test]
    async fn test_shared_buffers_with_aligned_data() {
        // Arrow file structure:
        // 1. Magic "ARROW1\0\0"
        // 2. Schema message (aligned)
        // 3. Record batch message (aligned)
        // 4. Footer
        // 5. Footer length (4 bytes)
        // 6. Magic "ARROW1\0\0"

        // For now, just test that our reader works with the regular file
        // and report on sharing status
        let table = make_all_types_table();
        let tables = vec![table.clone()];
        let temp = write_test_table_to_file(&tables).await;

        let rdr = FileTableReader::open(&temp.path()).unwrap();
        assert_eq!(rdr.num_batches(), 1);
        let table2 = rdr.read_batch(0).unwrap();

        // Count how many buffers are shared vs cloned
        let mut shared_count = 0;
        let mut cloned_count = 0;

        for col in &table2.cols {
            match &col.array {
                Array::NumericArray(na) => match na {
                    NumericArray::Int32(arr) if arr.data.is_shared() => shared_count += 1,
                    NumericArray::Int64(arr) if arr.data.is_shared() => shared_count += 1,
                    NumericArray::UInt32(arr) if arr.data.is_shared() => shared_count += 1,
                    NumericArray::UInt64(arr) if arr.data.is_shared() => shared_count += 1,
                    NumericArray::Float32(arr) if arr.data.is_shared() => shared_count += 1,
                    NumericArray::Float64(arr) if arr.data.is_shared() => shared_count += 1,
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::Int8(arr) if arr.data.is_shared() => shared_count += 1,
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::Int16(arr) if arr.data.is_shared() => shared_count += 1,
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::UInt8(arr) if arr.data.is_shared() => shared_count += 1,
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::UInt16(arr) if arr.data.is_shared() => shared_count += 1,
                    _ => cloned_count += 1,
                },
                Array::BooleanArray(arr) => {
                    if arr.data.bits.is_shared() {
                        shared_count += 1;
                    } else {
                        cloned_count += 1;
                    }
                }
                Array::TextArray(ta) => match ta {
                    TextArray::String32(arr) if arr.data.is_shared() => shared_count += 1,
                    #[cfg(feature = "large_string")]
                    TextArray::String64(arr) if arr.data.is_shared() => shared_count += 1,
                    TextArray::Categorical32(arr) if arr.data.is_shared() => shared_count += 1,
                    #[cfg(feature = "default_categorical_8")]
                    TextArray::Categorical8(arr) if arr.data.is_shared() => shared_count += 1,
                    #[cfg(feature = "extended_categorical")]
                    TextArray::Categorical16(arr) if arr.data.is_shared() => shared_count += 1,
                    #[cfg(feature = "extended_categorical")]
                    TextArray::Categorical64(arr) if arr.data.is_shared() => shared_count += 1,
                    _ => cloned_count += 1,
                },
                _ => {}
            }
        }

        debug!(
            "Shared buffers: {}, Cloned buffers: {}",
            shared_count, cloned_count
        );
        debug!("Note: Cloning is expected when file data is not 64-byte aligned.");
        debug!("The writer currently doesn't guarantee 64-byte alignment.");

        // We don't assert on specific counts because alignment depends on the writer
        // Just verify the file was read correctly
        assert_eq!(table2.n_rows, 4);
        assert_eq!(table2.cols.len(), table.cols.len());
    }

    #[tokio::test]
    async fn test_read_batch_window_matches_slice_clone() {
        let n: usize = 2048;
        let ids: Vec64<i32> = (0..n as i32).collect();
        let vals: Vec64<f64> = (0..n).map(|i| i as f64 * 0.5).collect();
        let labels: Vec<String> = (0..n).map(|i| format!("row_{i}")).collect();
        let label_refs: Vec64<&str> = labels.iter().map(String::as_str).collect();
        let table = Table::new(
            "windowed".to_string(),
            Some(vec![
                FieldArray::from_arr("ids", arr_i32!(ids)),
                FieldArray::from_arr("vals", arr_f64!(vals)),
                FieldArray::from_arr("labels", arr_str32!(label_refs)),
            ]),
        );

        let schema: Vec<Field> = table.schema().iter().map(|f| (**f).clone()).collect();
        let temp = NamedTempFile::new().unwrap();
        write_tables_to_file(temp.path().to_str().unwrap(), &[table.clone()], schema)
            .await
            .unwrap();
        let rdr = FileTableReader::open(&temp.path()).unwrap();

        // Windows at 512-row starts, including the ragged tail.
        for (off, len) in [(0usize, 512usize), (512, 512), (1024, 1024), (1536, 512)] {
            let window = rdr.read_batch_window(0, off, len).unwrap();
            let expected = table.slice_clone(off, len);
            assert_eq!(window.n_rows, len);
            for (w, e) in window.cols.iter().zip(expected.cols.iter()) {
                assert_eq!(w.array.to_string(), e.array.to_string(), "col {}", w.field.name);
            }
        }

        // Batch iteration covers every row once, in order.
        let mut rows = 0usize;
        for subbatch in rdr.batch_windows(0, 4096).unwrap() {
            let subbatch = subbatch.unwrap();
            let expected = table.slice_clone(rows, subbatch.n_rows);
            for (w, e) in subbatch.cols.iter().zip(expected.cols.iter()) {
                assert_eq!(w.array.to_string(), e.array.to_string(), "col {}", w.field.name);
            }
            rows += subbatch.n_rows;
        }
        assert_eq!(rows, n);

        // SuperTable variant carries the same total.
        let st = rdr.read_batch_windows(0, 4096).unwrap();
        assert_eq!(st.n_rows(), n);

        // Misaligned window start raises an error.
        assert!(rdr.read_batch_window(0, 100, 100).is_err());
    }

    /// Values of row `row` of the region test tables: a nullable integer, a
    /// 64-bit integer, a nullable float, a nullable string, a nullable
    /// boolean and a categorical value.
    #[cfg(feature = "arena")]
    fn region_row(row: usize) -> (Option<i32>, i64, Option<f64>, Option<String>, Option<bool>, &'static str) {
        (
            (row % 3 != 0).then_some(row as i32),
            row as i64 * 1_000,
            (row % 4 != 0).then_some(row as f64 / 2.0),
            (row % 5 != 0).then(|| format!("text {}", "x".repeat(row % 7))),
            (row % 6 != 0).then_some(row % 2 == 0),
            // Each batch of ten rows lists the categories in the same
            // order, giving its dictionary the same codes
            ["north", "south", "east"][(row % 10) % 3],
        )
    }

    /// A table of the region test columns for `rows`.
    #[cfg(feature = "arena")]
    fn region_table(rows: &[usize]) -> Table {
        use minarrow::{arr_bool_opt, arr_cat32, arr_f64_opt, arr_i32_opt, arr_i64, arr_str32_opt, vec64};
        let values: Vec<_> = rows.iter().map(|row| region_row(*row)).collect();
        let int: Vec64<Option<i32>> = values.iter().map(|v| v.0).collect();
        let wide: Vec<i64> = values.iter().map(|v| v.1).collect();
        let float: Vec64<Option<f64>> = values.iter().map(|v| v.2).collect();
        let text: Vec64<Option<String>> = values.iter().map(|v| v.3.clone()).collect();
        let flag: Vec64<Option<bool>> = values.iter().map(|v| v.4).collect();
        let region: Vec64<&str> = values.iter().map(|v| v.5).collect();
        let _ = vec64![0u8];
        Table::new(
            "regions".to_string(),
            Some(vec![
                FieldArray::from_arr("int", arr_i32_opt!(int)),
                FieldArray::from_arr("wide", arr_i64!(wide)),
                FieldArray::from_arr("float", arr_f64_opt!(float)),
                FieldArray::from_arr("text", arr_str32_opt!(text)),
                FieldArray::from_arr("flag", arr_bool_opt!(flag)),
                FieldArray::from_arr("region", arr_cat32!(region)),
            ]),
        )
    }

    // Read three batches from two files into a shared arena and verify each table.
    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_batch_into_reads_the_batches_of_several_files_into_one_arena() {
        use crate::models::streams::stream_arena::StreamArena;

        let first = [region_table(&(0..10).collect::<Vec<_>>()), region_table(&(10..14).collect::<Vec<_>>())];
        let second = [region_table(&(14..20).collect::<Vec<_>>())];
        let mut readers = Vec::new();
        let mut temps = Vec::new();
        for tables in [&first[..], &second[..]] {
            let schema: Vec<Field> = tables[0].schema().iter().map(|field| (**field).clone()).collect();
            let temp = NamedTempFile::new().unwrap();
            let path = temp.path().to_str().unwrap().to_string();
            write_tables_to_file(&path, tables, schema).await.unwrap();
            readers.push(FileTableReader::open(&path).unwrap());
            temps.push(temp);
        }

        let mut arena = StreamArena::new();
        let mut read = Vec::new();
        for (reader, batch) in [(&readers[0], 0), (&readers[0], 1), (&readers[1], 0)] {
            let start = arena.write_pos();
            read.push(reader.read_batch_into(batch, &mut arena).unwrap());
            assert!(arena.write_pos() > start, "the batch is written after the data before it");
        }
        for (restored_table, expected_table) in read.iter().zip(first.iter().chain(&second)) {
            assert_eq!(restored_table.n_rows, expected_table.n_rows);
            for (restored, expected) in restored_table.cols.iter().zip(&expected_table.cols) {
                for row in 0..expected_table.n_rows {
                    assert_eq!(
                        restored.array.value_to_string(row),
                        expected.array.value_to_string(row),
                        "{} at row {row}",
                        expected.field.name
                    );
                }
            }
        }
    }

    /// Creates a single-batch fixture and returns its temporary file and reader.
    #[cfg(feature = "arena")]
    async fn region_file(rows: &[usize]) -> (NamedTempFile, FileTableReader) {
        let table = region_table(rows);
        let schema: Vec<Field> = table.schema().iter().map(|field| (**field).clone()).collect();
        let temp = NamedTempFile::new().unwrap();
        let path = temp.path().to_str().unwrap().to_string();
        write_tables_to_file(&path, &[table], schema).await.unwrap();
        let reader = FileTableReader::open(&path).unwrap();
        (temp, reader)
    }

    /// Compares row counts, null positions, and values.
    #[cfg(feature = "arena")]
    fn assert_same_values(restored: &Table, expected: &Table) {
        assert_eq!(restored.n_rows, expected.n_rows, "row count");
        for (restored_column, expected_column) in restored.cols.iter().zip(&expected.cols) {
            for row in 0..expected.n_rows {
                let null = |array: &Array| array.null_mask().is_some_and(|mask| !mask.get(row));
                assert_eq!(
                    null(&restored_column.array),
                    null(&expected_column.array),
                    "null of {} at row {row}",
                    expected_column.field.name
                );
                assert_eq!(
                    restored_column.array.value_to_string(row),
                    expected_column.array.value_to_string(row),
                    "{} at row {row}",
                    expected_column.field.name
                );
            }
        }
    }

    /// Applies the same ordered list of source ranges to every output column
    /// and compares the result with a table built from the selected rows.
    #[cfg(feature = "arena")]
    async fn assert_ranges_assemble(file_rows: usize, order: &[(usize, std::ops::Range<usize>)]) {
        let (_first_file, first) = region_file(&(0..file_rows).collect::<Vec<_>>()).await;
        let (_second_file, second) = region_file(&(file_rows..2 * file_rows).collect::<Vec<_>>()).await;
        let expected_rows: Vec<usize> =
            order.iter().flat_map(|(file, rows)| rows.clone().map(move |row| file * file_rows + row)).collect();
        let fields: Vec<Field> = first.schema().iter().map(|field| (**field).clone()).collect();
        let columns: Vec<Vec<(&FileTableReader, usize, std::ops::Range<usize>)>> = (0..fields.len())
            .map(|column| {
                order.iter().map(|(file, rows)| (if *file == 0 { &first } else { &second }, column, rows.clone())).collect()
            })
            .collect();
        let restored = FileTableReader::read_column_ranges("ranges", &fields, &columns).unwrap();
        assert_same_values(&restored, &region_table(&expected_rows));
    }

    // Output ranges starting at rows 6, 11, and 14 exercise partial-byte writes.
    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_column_ranges_assembles_pieces_of_several_files_into_one_table() {
        assert_ranges_assemble(10, &[(1, 3..9), (0, 1..6), (0, 7..10), (1, 9..10)]).await;
    }

    // Exercise multi-chunk bitmap reads at unaligned source and destination offsets.
    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_column_ranges_assembles_long_pieces_at_unaligned_rows() {
        assert_ranges_assemble(40_000, &[(1, 3..37_005), (0, 5..30_005), (0, 39_990..40_000)]).await;
    }

    // Alternate source files by column while selecting the same row range.
    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_column_ranges_reads_each_column_from_its_own_files() {
        let (_first_file, first) = region_file(&(0..10).collect::<Vec<_>>()).await;
        let (_second_file, second) = region_file(&(10..20).collect::<Vec<_>>()).await;
        let fields: Vec<Field> = first.schema().iter().map(|field| (**field).clone()).collect();
        let columns: Vec<Vec<(&FileTableReader, usize, std::ops::Range<usize>)>> = (0..fields.len())
            .map(|column| vec![(if column % 2 == 0 { &first } else { &second }, column, 2..8)])
            .collect();
        let restored = FileTableReader::read_column_ranges("columns", &fields, &columns).unwrap();
        let from_first = region_table(&(2..8).collect::<Vec<_>>());
        let from_second = region_table(&(12..18).collect::<Vec<_>>());
        for (column, restored_column) in restored.cols.iter().enumerate() {
            let expected = if column % 2 == 0 { &from_first } else { &from_second };
            for row in 0..restored.n_rows {
                assert_eq!(
                    restored_column.array.value_to_string(row),
                    expected.cols[column].array.value_to_string(row),
                    "{} at row {row}",
                    restored_column.field.name
                );
            }
        }
    }

    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_column_ranges_refuses_rows_outside_the_batch_and_uneven_columns() {
        let (_file, reader) = region_file(&(0..3).collect::<Vec<_>>()).await;
        let fields: Vec<Field> = reader.schema()[..2].iter().map(|field| (**field).clone()).collect();
        let outside =
            FileTableReader::read_column_ranges("outside", &fields, &[vec![(&reader, 0, 2..4)], vec![(&reader, 1, 2..4)]])
                .unwrap_err();
        assert_eq!(outside.kind(), std::io::ErrorKind::InvalidInput);
        let uneven =
            FileTableReader::read_column_ranges("uneven", &fields, &[vec![(&reader, 0, 0..3)], vec![(&reader, 1, 0..2)]])
                .unwrap_err();
        assert_eq!(uneven.kind(), std::io::ErrorKind::InvalidInput);
    }

}
