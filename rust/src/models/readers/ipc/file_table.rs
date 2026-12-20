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
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use flatbuffers::Vector;
use minarrow::{Field, SuperTable, Table};
#[cfg(feature = "arena")]
use minarrow::structs::dictionary::CategoryManagerT;
#[cfg(feature = "arena")]
use minarrow::{AAMaker, Arena, ArenaRegion, Array, ArrowType, Bitmask, Buffer, CategoricalArray, Integer, TextArray, Vec64};
#[cfg(all(feature = "arena", feature = "datetime"))]
use minarrow::Dt;

use crate::arrow::file::org::apache::arrow::flatbuf as fbf;
use crate::arrow::message::org::apache::arrow::flatbuf as fbm;
use crate::constants::ARROW_MAGIC_NUMBER;
#[cfg(feature = "arena")]
use crate::models::streams::stream_arena::StreamArena;
use crate::models::decoders::ipc::parser::{
    IpcDictionaries, convert_fb_field_to_arrow, decode_record_batch, handle_dictionary_batch,
};
#[cfg(feature = "arena")]
use crate::models::decoders::ipc::parser::data_buffer_count;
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

    /// Writes rows `rows` of record batch `idx` into the caller's arena
    /// regions, at row `row_offset` of each column's regions.
    ///
    /// `regions` holds one entry per schema field, as `Table::from_arena`
    /// reads them, sized for the caller's total rows. A `None` region skips
    /// its column, allowing callers to assemble a table from columns held in
    /// different files or at different row ranges. The batch metadata is
    /// read first, and each column buffer's bytes for the requested rows are
    /// then read from the file or object straight into the regions, through
    /// positional reads or one ranged request per buffer. Reading a table's
    /// batches, or row ranges of several files, into the same regions at
    /// consecutive row offsets assembles one table in one allocation.
    ///
    /// ## Behaviour
    /// - Null masks and boolean values are written at the row offset, which
    ///   need not be a multiple of eight, through [`Bitmask::window_bytes`].
    ///   Columns without nulls set their mask bits when the region has a
    ///   mask.
    /// - String offsets are rebased onto the values already in the region:
    ///   the offset at `row_offset` gives where the requested values are
    ///   written, and is zero for the first row.
    /// - Categorical codes are written as stored. The caller supplies the
    ///   dictionary in the region.
    /// - The value width of fixed-width columns is the column buffer's
    ///   length divided by the batch's rows.
    /// - Returns `ErrorKind::Unsupported` for compressed batches and interval
    ///   columns, `ErrorKind::InvalidInput` for rows outside the batch, regions
    ///   that do not match the schema or are too small, and columns with nulls
    ///   when the region has no mask.
    #[cfg(feature = "arena")]
    pub fn read_batch_into(
        &self,
        idx: usize,
        rows: Range<usize>,
        arena: &mut Arena,
        regions: &[Option<AAMaker>],
        row_offset: usize,
    ) -> io::Result<()> {
        let invalid_input = |reason: String| io::Error::new(io::ErrorKind::InvalidInput, reason);
        let invalid_data = |reason: &str| io::Error::new(io::ErrorKind::InvalidData, reason.to_string());
        if regions.len() != self.schema.len() {
            return Err(invalid_input(format!(
                "{} regions for {} schema fields",
                regions.len(),
                self.schema.len()
            )));
        }
        let (n_rows, columns) = self.batch_buffers(idx)?;
        if rows.start > rows.end || rows.end > n_rows {
            return Err(invalid_input(format!("rows {rows:?} outside the batch of {n_rows} rows")));
        }

        let count = rows.len();
        for ((field, region), buffers) in self.schema.iter().zip(regions).zip(&columns) {
            // Skip columns without a region, and columns of the Null layout,
            // which has no buffers
            let Some(region) = region else { continue };
            if field.dtype == ArrowType::Null {
                continue;
            }
            let mask = match region {
                AAMaker::Primitive { mask, .. }
                | AAMaker::String { mask, .. }
                | AAMaker::Boolean { mask, .. }
                | AAMaker::Categorical { mask, .. }
                | AAMaker::SharedCategorical { mask, .. } => mask,
                #[cfg(feature = "datetime")]
                AAMaker::Temporal { mask, .. } => mask,
            };
            match (buffers.null_mask, mask) {
                (Some((offset, len)), Some(mask)) if buffers.null_count > 0 && len > 0 => {
                    if len < n_rows.div_ceil(8) {
                        return Err(invalid_data("null mask too short"));
                    }
                    self.read_bits_into(arena, mask, offset, rows.start, row_offset, count)?;
                }
                (Some((_, len)), None) if buffers.null_count > 0 && len > 0 => {
                    return Err(invalid_input(format!(
                        "column '{}' has nulls and its region has no mask",
                        field.name
                    )));
                }
                (_, Some(mask)) => {
                    let mut bits = region_bitmask(arena, mask, row_offset + count)?;
                    bits.set_range(row_offset, row_offset + count, true);
                }
                (_, None) => {}
            }

            let data = |index: usize| {
                buffers.data.get(index).copied().ok_or_else(|| invalid_data("buffer index OOB"))
            };
            match (region, &field.dtype) {
                (AAMaker::String { offsets, data: values, .. }, ArrowType::String) => {
                    self.read_strings_into::<u32>(arena, (offsets, values), data(0)?, data(1)?, rows.start, row_offset, count)?;
                }
                #[cfg(feature = "large_string")]
                (AAMaker::String { offsets, data: values, .. }, ArrowType::LargeString) => {
                    self.read_strings_into::<u64>(arena, (offsets, values), data(0)?, data(1)?, rows.start, row_offset, count)?;
                }
                (AAMaker::Boolean { data: values, .. }, ArrowType::Boolean) => {
                    let (offset, len) = data(0)?;
                    if len < n_rows.div_ceil(8) {
                        return Err(invalid_data("boolean buffer too short"));
                    }
                    self.read_bits_into(arena, values, offset, rows.start, row_offset, count)?;
                }
                (region, dtype) => {
                    let values = match region {
                        AAMaker::Primitive { data, .. } => data,
                        #[cfg(feature = "datetime")]
                        AAMaker::Temporal { data, .. } => data,
                        AAMaker::Categorical { indices, .. } | AAMaker::SharedCategorical { indices, .. } => indices,
                        _ => {
                            return Err(invalid_input(format!(
                                "the region of column '{}' does not match its type {dtype:?}",
                                field.name
                            )));
                        }
                    };
                    if count == 0 {
                        continue;
                    }
                    let (offset, len) = data(0)?;
                    let width = fixed_width_of(len, n_rows, field)?;
                    let target = arena
                        .region_as_mut_slice::<u8>(values)
                        .get_mut(row_offset * width..(row_offset + count) * width)
                        .ok_or_else(|| invalid_input(format!("the region of column '{}' is too small", field.name)))?;
                    self.source.read_at(target, offset + (rows.start * width) as u64)?;
                }
            }
        }
        Ok(())
    }

    /// Reads a table from row ranges of columns held in several Arrow IPC
    /// files, writing every column once into one allocation.
    ///
    /// `columns[j]` lists the pieces of column `j` of `fields`, in order, as
    /// `(reader, column, rows)`, where `rows` are rows of column `column` of
    /// the reader's record batch. Each file must hold one record batch.
    ///
    /// The arena is sized from the batches' metadata and from the string
    /// offsets at the piece boundaries. Each piece is then read from the file
    /// or object into its column's region through [`Self::read_batch_into`],
    /// and the returned columns are zero-copy views over the arena, built
    /// with `Table::from_arena`.
    ///
    /// ## Behaviour
    /// - Columns have a null mask when their field, or any file column in
    ///   their pieces, is nullable.
    /// - Categorical columns share the longest dictionary among their files,
    ///   without copying it. The other files' dictionaries must be prefixes
    ///   of it, which keeps their codes valid.
    /// - Returns `ErrorKind::InvalidInput` for columns with different row
    ///   counts, pieces outside their batch, files with more than one record
    ///   batch, and file columns that differ in type from their field.
    #[cfg(feature = "arena")]
    pub fn read_column_ranges(
        name: impl Into<String>,
        fields: &[Field],
        columns: &[Vec<(&FileTableReader, usize, Range<usize>)>],
    ) -> io::Result<Table> {
        let invalid_input = |reason: String| io::Error::new(io::ErrorKind::InvalidInput, reason);
        if fields.len() != columns.len() {
            return Err(invalid_input(format!("{} column piece lists for {} fields", columns.len(), fields.len())));
        }
        let n_rows: usize = columns.first().map_or(0, |pieces| pieces.iter().map(|(_, _, rows)| rows.len()).sum());

        // Read the metadata of each file's batch once per reader
        let mut batches: Vec<BatchBuffers> = Vec::new();
        for (reader, _, _) in columns.iter().flatten() {
            if batches.iter().any(|batch| std::ptr::eq(batch.reader, *reader)) {
                continue;
            }
            if reader.num_batches() != 1 {
                return Err(invalid_input(format!("a file of {} record batches", reader.num_batches())));
            }
            let (rows, columns) = reader.batch_buffers(0)?;
            batches.push(BatchBuffers { reader: *reader, rows, columns });
        }
        let batch = |reader: &FileTableReader| {
            batches.iter().find(|batch| std::ptr::eq(batch.reader, reader)).expect("each reader's batch is read above")
        };

        // Size the regions of each column from its pieces
        let mut entries: Vec<(usize, usize)> = Vec::new();
        let mut planned: Vec<(PlannedRegions, bool)> = Vec::with_capacity(fields.len());
        let mut schema: Vec<Arc<Field>> = Vec::with_capacity(fields.len());
        for (field, pieces) in fields.iter().zip(columns) {
            if pieces.iter().map(|(_, _, rows)| rows.len()).sum::<usize>() != n_rows {
                return Err(invalid_input(format!("column '{}' differs in row count", field.name)));
            }
            let mut nullable = field.nullable;
            for (reader, column, rows) in pieces {
                let source = reader
                    .schema()
                    .get(*column)
                    .ok_or_else(|| invalid_input(format!("a piece of '{}' reads a column the file does not hold", field.name)))?;
                if source.dtype != field.dtype {
                    return Err(invalid_input(format!("a file column of '{}' is of type {:?}", field.name, source.dtype)));
                }
                if rows.start > rows.end || rows.end > batch(reader).rows {
                    return Err(invalid_input(format!("a piece of '{}' reads rows {rows:?} outside its batch", field.name)));
                }
                nullable |= source.nullable;
            }
            if nullable {
                entries.push((n_rows.div_ceil(8), 1));
            }
            let regions = match &field.dtype {
                ArrowType::Null => PlannedRegions::Null,
                ArrowType::Boolean => {
                    entries.push((n_rows.div_ceil(8), 1));
                    PlannedRegions::Boolean
                }
                ArrowType::String => {
                    let bytes = string_bytes::<u32>(pieces, &batches)?;
                    entries.push(((n_rows + 1) * 4, 1));
                    entries.push((bytes, 1));
                    PlannedRegions::Strings(4, bytes)
                }
                #[cfg(feature = "large_string")]
                ArrowType::LargeString => {
                    let bytes = string_bytes::<u64>(pieces, &batches)?;
                    entries.push(((n_rows + 1) * 8, 1));
                    entries.push((bytes, 1));
                    PlannedRegions::Strings(8, bytes)
                }
                dtype => {
                    // Derive the width of fixed-width values from the file buffers
                    let mut width = 0;
                    for (reader, column, _) in pieces {
                        let batch = batch(reader);
                        if batch.rows > 0 {
                            let len = batch.columns[*column].data.first().map_or(0, |(_, len)| *len);
                            width = fixed_width_of(len, batch.rows, field)?;
                            break;
                        }
                    }
                    entries.push((n_rows * width, 1));
                    match dtype {
                        ArrowType::Dictionary(_) => PlannedRegions::Categorical(width, shared_dictionary(field, pieces)?),
                        #[cfg(feature = "datetime")]
                        ArrowType::DateTime(dt) => PlannedRegions::Temporal(width, dt.clone()),
                        _ => PlannedRegions::Fixed(width),
                    }
                }
            };
            planned.push((regions, nullable));
            schema.push(Arc::new(Field { nullable, ..field.clone() }));
        }

        let mut arena = Arena::with_capacity(Arena::capacity_for_regions(&entries));
        let mut regions: Vec<Option<AAMaker>> = Vec::with_capacity(planned.len());
        for (planned, nullable) in planned {
            let mask = nullable.then(|| arena.reserve_slice::<u8>(n_rows.div_ceil(8)));
            regions.push(Some(match planned {
                PlannedRegions::Null => AAMaker::Primitive { data: ArenaRegion::EMPTY, mask: None },
                PlannedRegions::Boolean => AAMaker::Boolean { data: arena.reserve_slice::<u8>(n_rows.div_ceil(8)), mask },
                PlannedRegions::Strings(width, bytes) => AAMaker::String {
                    offsets: arena.reserve_slice::<u8>((n_rows + 1) * width),
                    data: arena.reserve_slice::<u8>(bytes),
                    mask,
                },
                PlannedRegions::Fixed(width) => AAMaker::Primitive { data: arena.reserve_slice::<u8>(n_rows * width), mask },
                #[cfg(feature = "datetime")]
                PlannedRegions::Temporal(width, dtype) => {
                    AAMaker::Temporal { data: arena.reserve_slice::<u8>(n_rows * width), mask, dtype }
                }
                PlannedRegions::Categorical(width, source) => {
                    AAMaker::SharedCategorical { indices: arena.reserve_slice::<u8>(n_rows * width), mask, source }
                }
            }));
        }

        // Read each piece into its column's region after the rows already
        // written, grouping pieces that share a file and row range into one
        // call
        let mut calls: Vec<(&FileTableReader, Range<usize>, usize, Vec<(usize, usize)>)> = Vec::new();
        for (j, pieces) in columns.iter().enumerate() {
            let mut row_offset = 0;
            for (reader, column, rows) in pieces {
                let call = calls.iter_mut().find(|(seen, seen_rows, seen_offset, taken)| {
                    std::ptr::eq(*seen, *reader)
                        && seen_rows == rows
                        && *seen_offset == row_offset
                        && taken.iter().all(|(_, seen_column)| seen_column != column)
                });
                match call {
                    Some((_, _, _, taken)) => taken.push((j, *column)),
                    None => calls.push((*reader, rows.clone(), row_offset, vec![(j, *column)])),
                }
                row_offset += rows.len();
            }
        }
        for (reader, rows, row_offset, taken) in calls {
            let mut call: Vec<Option<AAMaker>> = (0..reader.schema().len()).map(|_| None).collect();
            for (j, column) in &taken {
                call[*column] = regions[*j].take();
            }
            let read = reader.read_batch_into(0, rows, &mut arena, &call, row_offset);
            for (j, column) in &taken {
                regions[*j] = call[*column].take();
            }
            read?;
        }

        let regions: Vec<AAMaker> = regions.into_iter().flatten().collect();
        Ok(Table::from_arena(name, &schema, arena, regions, n_rows))
    }

    /// Returns the rows of record batch `idx` and the buffers of each of its
    /// columns, read from the batch's metadata without reading its body.
    ///
    /// Null mask buffers are found in the same way as `decode_record_batch`
    /// finds them: always for nullable fields, and for other fields when the
    /// buffer's length matches an empty or full mask. Returns
    /// `ErrorKind::Unsupported` for compressed batches.
    #[cfg(feature = "arena")]
    fn batch_buffers(&self, idx: usize) -> io::Result<(usize, Vec<ColumnBuffers>)> {
        let invalid_data = |reason: &str| io::Error::new(io::ErrorKind::InvalidData, reason.to_string());
        let blk = self
            .record_blocks
            .get(idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "batch idx OOB"))?;
        let mut meta_buf = vec![0u8; blk.meta_bytes];
        self.source.read_at(&mut meta_buf, blk.offset as u64)?;
        let meta = Self::parse_frame_header(&meta_buf)?;
        let fb_msg = flatbuffers::root::<fbm::Message>(meta)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad record msg: {e}")))?;
        let rec = fb_msg
            .header_as_record_batch()
            .ok_or_else(|| invalid_data("expected RecordBatch header"))?;
        if rec.compression().is_some() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "compressed record batches are not read into regions",
            ));
        }
        let nodes = rec.nodes().ok_or_else(|| invalid_data("no nodes"))?;
        let buffers = rec.buffers().ok_or_else(|| invalid_data("no buffers"))?;
        if nodes.len() != self.schema.len() {
            return Err(invalid_data("record batch node count differs from the schema"));
        }
        let n_rows = usize::try_from(rec.length()).map_err(|_| invalid_data("negative row count"))?;

        let body_start = (blk.offset + blk.meta_bytes) as u64;
        let mut buffer_idx = 0usize;
        // Absolute offset and length of the next buffer of the body
        let next_buffer = |buffer_idx: &mut usize| -> io::Result<(u64, usize)> {
            if *buffer_idx >= buffers.len() {
                return Err(invalid_data("buffer index OOB"));
            }
            let buffer = buffers.get(*buffer_idx);
            *buffer_idx += 1;
            let (offset, len) = (buffer.offset() as usize, buffer.length() as usize);
            match offset.checked_add(len) {
                Some(end) if end <= blk.body_bytes => Ok((body_start + offset as u64, len)),
                _ => Err(invalid_data("buffer out of bounds")),
            }
        };

        let mut columns = Vec::with_capacity(self.schema.len());
        for (col_idx, field) in self.schema.iter().enumerate() {
            // The Arrow Null layout has no buffers, including the null mask
            if field.dtype == ArrowType::Null {
                columns.push(ColumnBuffers { null_count: 0, null_mask: None, data: Vec::new() });
                continue;
            }
            let null_mask = if field.nullable {
                Some(next_buffer(&mut buffer_idx)?)
            } else {
                let next = buffer_idx.min(buffers.len().saturating_sub(1));
                let len = buffers.get(next).length() as usize;
                if buffer_idx < buffers.len() && (len == 0 || len == n_rows.div_ceil(8)) {
                    next_buffer(&mut buffer_idx)?;
                }
                None
            };
            let data = (0..data_buffer_count(&field.dtype)).map(|_| next_buffer(&mut buffer_idx)).collect::<io::Result<Vec<_>>>()?;
            columns.push(ColumnBuffers { null_count: nodes.get(col_idx).null_count() as usize, null_mask, data });
        }
        Ok((n_rows, columns))
    }

    /// Writes bits `from..from + count` of the bit-packed buffer at absolute
    /// offset `offset` into `region` from bit `at`.
    ///
    /// The source bytes are read in fixed stack chunks, and
    /// [`Bitmask::window_bytes`] shifts each chunk's window to the
    /// destination. Whole destination bytes are written as bytes, and the bits
    /// before the first and after the last whole byte through
    /// [`Bitmask::set`], leaving the neighbouring bits of the region as they
    /// are.
    #[cfg(feature = "arena")]
    fn read_bits_into(
        &self,
        arena: &mut Arena,
        region: &ArenaRegion,
        offset: u64,
        from: usize,
        at: usize,
        count: usize,
    ) -> io::Result<()> {
        let mut chunk = [0u8; BIT_CHUNK_BYTES];
        // Reads the source bytes holding bits `bit..bit + bits`, and returns
        // them with the window's offset in the first byte
        let read_window = |chunk: &mut [u8], bit: usize, bits: usize| -> io::Result<(usize, usize)> {
            let bytes = (bit % 8 + bits).div_ceil(8);
            self.source.read_at(&mut chunk[..bytes], offset + (bit / 8) as u64)?;
            Ok((bytes, bit % 8))
        };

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
            let target = arena
                .region_as_mut_slice::<u8>(region)
                .get_mut(first_byte + done / 8..first_byte + (done + bits) / 8)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "a bit region is too small"))?;
            for (byte, value) in target.iter_mut().zip(Bitmask::window_bytes(&chunk[..bytes], shift, bits)) {
                *byte = value;
            }
            done += bits;
        }

        let mut bits = region_bitmask(arena, region, at + count)?;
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

    /// Writes the string offsets and values of rows `from..from + count` into
    /// the offset and value regions from row `at`, rebasing the offsets onto
    /// the values already written. `T` is the offset type of the column.
    ///
    /// The source offsets are read straight into the offset region and then
    /// rebased in place, and the values are read straight into the value
    /// region.
    #[cfg(feature = "arena")]
    #[allow(clippy::too_many_arguments)]
    fn read_strings_into<T: Integer>(
        &self,
        arena: &mut Arena,
        (offsets, data): (&ArenaRegion, &ArenaRegion),
        (offsets_at, offsets_len): (u64, usize),
        (data_at, data_len): (u64, usize),
        from: usize,
        at: usize,
        count: usize,
    ) -> io::Result<()> {
        let width = size_of::<T>();
        let too_small = || io::Error::new(io::ErrorKind::InvalidInput, "a string region is too small");
        let invalid = |reason: &str| io::Error::new(io::ErrorKind::InvalidData, reason.to_string());
        if offsets_len < (from + count + 1) * width {
            return Err(invalid("string offsets too short"));
        }

        // The offset of the first requested row, and where its values go
        let mut first = [0u8; 8];
        self.source.read_at(&mut first[..width], offsets_at + (from * width) as u64)?;
        let source_base = if width == 4 {
            u32::from_le_bytes(first[..4].try_into().unwrap()) as usize
        } else {
            u64::from_le_bytes(first) as usize
        };
        let target_offsets = arena.region_as_mut_slice::<T>(offsets);
        let target_offsets = target_offsets.get_mut(at..=at + count).ok_or_else(too_small)?;
        if at == 0 {
            target_offsets[0] = T::from_usize(0);
        }
        let target_base = target_offsets[0].to_usize();

        // The offsets of the requested rows, rebased onto the values written
        // before them
        let bytes = arena.region_as_mut_slice::<u8>(offsets);
        self.source.read_at(
            &mut bytes[(at + 1) * width..(at + count + 1) * width],
            offsets_at + ((from + 1) * width) as u64,
        )?;
        let target_offsets = &mut arena.region_as_mut_slice::<T>(offsets)[at + 1..=at + count];
        let mut source_end = source_base;
        for offset in target_offsets.iter_mut() {
            let value = offset.to_usize();
            if value < source_end {
                return Err(invalid("string offsets decrease"));
            }
            source_end = value;
            *offset = T::from_usize(target_base + (value - source_base));
        }
        if source_end > data_len {
            return Err(invalid("string values out of bounds"));
        }

        let values = arena
            .region_as_mut_slice::<u8>(data)
            .get_mut(target_base..target_base + (source_end - source_base))
            .ok_or_else(too_small)?;
        self.source.read_at(values, data_at + source_base as u64)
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
        let total = blk.meta_bytes + blk.body_bytes;
        let mut arena = self.block_arena.lock().unwrap();
        // Rewind over the previous block once its windows have dropped,
        // so the read lands on already-committed pages instead of
        // faulting fresh ones for every block.
        arena.recycle_if_free();
        arena.ensure_capacity(total);
        let start = arena.write_pos();
        let spare = arena.spare_uninit();
        self.source.read_at_uninit(&mut spare[..total], blk.offset as u64)?;
        // SAFETY: read_at_uninit filled the entire requested region.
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

/// Metadata of a file's single record batch, as read by
/// [`FileTableReader::read_column_ranges`].
#[cfg(feature = "arena")]
struct BatchBuffers<'a> {
    reader: &'a FileTableReader,
    rows: usize,
    columns: Vec<ColumnBuffers>,
}

/// Arena regions planned for one column of
/// [`FileTableReader::read_column_ranges`], before they are reserved. Widths
/// are in bytes.
#[cfg(feature = "arena")]
enum PlannedRegions {
    Null,
    Boolean,
    /// String offsets of the given width, and the value bytes.
    Strings(usize, usize),
    Fixed(usize),
    #[cfg(feature = "datetime")]
    Temporal(usize, Dt),
    /// Codes of the given width, and an empty array holding the dictionary
    /// the codes refer to.
    Categorical(usize, Array),
}

/// Returns the string value bytes held by the pieces of a string column,
/// from the offsets at each piece's first and last row. `T` is the column's
/// offset type.
#[cfg(feature = "arena")]
fn string_bytes<T: Integer>(
    pieces: &[(&FileTableReader, usize, Range<usize>)],
    batches: &[BatchBuffers<'_>],
) -> io::Result<usize> {
    let invalid_data = |reason: &str| io::Error::new(io::ErrorKind::InvalidData, reason.to_string());
    let width = size_of::<T>();
    let mut total = 0;
    for (reader, column, rows) in pieces {
        let batch = batches
            .iter()
            .find(|batch| std::ptr::eq(batch.reader, *reader))
            .expect("each reader's batch is read before its pieces");
        let (offsets_at, offsets_len) =
            batch.columns[*column].data.first().copied().ok_or_else(|| invalid_data("a string column without offsets"))?;
        if offsets_len < (rows.end + 1) * width {
            return Err(invalid_data("string offsets too short"));
        }
        let mut bounds = [0usize; 2];
        for (bound, row) in bounds.iter_mut().zip([rows.start, rows.end]) {
            let mut bytes = [0u8; 8];
            reader.source.read_at(&mut bytes[..width], offsets_at + (row * width) as u64)?;
            *bound = u64::from_le_bytes(bytes) as usize;
        }
        total += bounds[1].checked_sub(bounds[0]).ok_or_else(|| invalid_data("string offsets decrease"))?;
    }
    Ok(total)
}

/// Returns an empty categorical array holding the longest dictionary among
/// the files of a column's pieces, for the column's
/// `AAMaker::SharedCategorical` region.
///
/// Returns `ErrorKind::InvalidData` when another file's dictionary is not a
/// prefix of it, as that file's codes would refer to other values.
#[cfg(feature = "arena")]
fn shared_dictionary(field: &Field, pieces: &[(&FileTableReader, usize, Range<usize>)]) -> io::Result<Array> {
    let dictionaries: Vec<CategoryManagerT> = pieces
        .iter()
        .filter_map(|(reader, column, _)| reader.dictionaries.get(reader.dictionaries.column_id(*column)?).cloned())
        .collect();
    let longest = dictionaries
        .iter()
        .max_by_key(|dictionary| dictionary.len())
        .cloned()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("column '{}' has no dictionary", field.name)))?;
    let differ = || io::Error::new(io::ErrorKind::InvalidData, format!("the dictionaries of column '{}' differ", field.name));
    macro_rules! shared {
        ($variant:ident, $array:ident, $index:ty, $longest:expr) => {{
            for dictionary in &dictionaries {
                match dictionary {
                    CategoryManagerT::$variant(dictionary) if dictionary.is_prefix_of($longest) => {}
                    _ => return Err(differ()),
                }
            }
            Ok(Array::TextArray(TextArray::$array(Arc::new(CategoricalArray {
                data: Buffer::from(Vec64::<$index>::new()),
                dictionary: $longest.clone(),
                null_mask: None,
            }))))
        }};
    }
    match &longest {
        #[cfg(feature = "default_categorical_8")]
        CategoryManagerT::U8(longest) => shared!(U8, Categorical8, u8, longest),
        #[cfg(feature = "extended_categorical")]
        CategoryManagerT::U16(longest) => shared!(U16, Categorical16, u16, longest),
        CategoryManagerT::U32(longest) => shared!(U32, Categorical32, u32, longest),
        #[cfg(feature = "extended_categorical")]
        CategoryManagerT::U64(longest) => shared!(U64, Categorical64, u64, longest),
    }
}

/// Buffers of one column of a record batch, as absolute offsets and lengths
/// in the file or object.
#[cfg(feature = "arena")]
struct ColumnBuffers {
    null_count: usize,
    null_mask: Option<(u64, usize)>,
    data: Vec<(u64, usize)>,
}

/// Returns the value width of a fixed-width column from its buffer of `len`
/// bytes holding `n_rows` values.
///
/// Returns `ErrorKind::Unsupported` when the buffer does not divide into
/// values of 1, 2, 4, 8 or 16 bytes, for example for interval columns.
#[cfg(feature = "arena")]
fn fixed_width_of(len: usize, n_rows: usize, field: &Field) -> io::Result<usize> {
    let width = len.checked_div(n_rows).unwrap_or(0);
    if n_rows == 0 || len % n_rows != 0 || !matches!(width, 1 | 2 | 4 | 8 | 16) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("column '{}' of type {:?} is not read into regions", field.name, field.dtype),
        ));
    }
    Ok(width)
}

/// Size of the stack chunks that null masks and boolean values are read
/// through.
#[cfg(feature = "arena")]
const BIT_CHUNK_BYTES: usize = 4096;

/// Returns the first `len` bits of `region` as a `Bitmask` that writes to the
/// arena's bytes in place, through [`Bitmask::from_unsafe_mut`].
///
/// The region's bytes must not be accessed through `arena` while the bitmask
/// is held.
#[cfg(feature = "arena")]
fn region_bitmask(arena: &mut Arena, region: &ArenaRegion, len: usize) -> io::Result<Bitmask> {
    let bytes = arena.region_as_mut_slice::<u8>(region);
    if bytes.len() < len.div_ceil(8) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "a bit region is too small"));
    }
    // SAFETY: the arena's backing allocation is fixed in size and outlives
    // the bitmask at every call site, the region holds `len.div_ceil(8)`
    // bytes, and the callers write these bytes only through the bitmask
    // while it is held.
    Ok(unsafe { Bitmask::from_unsafe_mut(bytes.as_mut_ptr(), len) })
}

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

    /// Row ranges of two record batches read into one set of regions, at
    /// row offsets that are not multiples of eight, restore every value,
    /// null and string of the rows in the order they were read.
    /// Reads `pieces`, each a batch and a row range of it, from a file of two
    /// record batches of `batch_rows` rows into one allocation, and checks the
    /// assembled table against the same rows built directly.
    #[cfg(feature = "arena")]
    async fn assert_pieces_assemble(batch_rows: usize, pieces: &[(usize, Range<usize>)]) {
        use minarrow::{AAMaker, Arena, TextArray};

        let first: Vec<usize> = (0..batch_rows).collect();
        let second: Vec<usize> = (batch_rows..2 * batch_rows).collect();
        let tables = [region_table(&first), region_table(&second)];
        let schema: Vec<Field> = tables[0].schema().iter().map(|field| (**field).clone()).collect();
        let temp = NamedTempFile::new().unwrap();
        let path = temp.path().to_str().unwrap().to_string();
        write_tables_to_file(&path, &tables, schema).await.unwrap();
        let reader = FileTableReader::open(&path).unwrap();
        assert_eq!(reader.num_batches(), 2);

        let expected_rows: Vec<usize> =
            pieces.iter().flat_map(|(batch, rows)| rows.clone().map(move |row| batch * batch_rows + row)).collect();
        let n_rows = expected_rows.len();
        let expected = region_table(&expected_rows);
        let text_bytes: usize = expected_rows.iter().filter_map(|row| region_row(*row).3).map(|text| text.len()).sum();

        let mask_bytes = n_rows.div_ceil(8);
        let mut arena = Arena::with_capacity(64 * 16 + n_rows * 64 + text_bytes + 64 * 16);
        let mask = |arena: &mut Arena| Some(arena.reserve_slice::<u8>(mask_bytes));
        let dictionary = match &reader.read_batch(0).unwrap().cols[5].array {
            Array::TextArray(TextArray::Categorical32(array)) => Vec64::from(array.unique_values().to_vec()),
            other => panic!("a categorical column, found {other:?}"),
        };
        let regions: Vec<Option<AAMaker>> = [
            AAMaker::Primitive { data: arena.reserve_slice::<i32>(n_rows), mask: mask(&mut arena) },
            AAMaker::Primitive { data: arena.reserve_slice::<i64>(n_rows), mask: None },
            AAMaker::Primitive { data: arena.reserve_slice::<f64>(n_rows), mask: mask(&mut arena) },
            AAMaker::String {
                offsets: arena.reserve_slice::<u32>(n_rows + 1),
                data: arena.reserve_slice::<u8>(text_bytes),
                mask: mask(&mut arena),
            },
            AAMaker::Boolean { data: arena.reserve_slice::<u8>(mask_bytes), mask: mask(&mut arena) },
            AAMaker::Categorical { indices: arena.reserve_slice::<u32>(n_rows), mask: None, unique_values: dictionary },
        ]
        .into_iter()
        .map(Some)
        .collect();

        let mut row_offset = 0;
        for (batch, rows) in pieces {
            reader.read_batch_into(*batch, rows.clone(), &mut arena, &regions, row_offset).unwrap();
            row_offset += rows.len();
        }
        let table_schema = reader.schema().to_vec();
        let regions: Vec<AAMaker> = regions.into_iter().flatten().collect();
        let restored = Table::from_arena("regions", &table_schema, arena, regions, n_rows);

        for (restored, expected) in restored.cols.iter().zip(&expected.cols) {
            for row in 0..n_rows {
                let null = |array: &Array| array.null_mask().is_some_and(|mask| !mask.get(row));
                assert_eq!(null(&restored.array), null(&expected.array), "null of {} at row {row}", expected.field.name);
                assert_eq!(
                    restored.array.value_to_string(row),
                    expected.array.value_to_string(row),
                    "{} at row {row}",
                    expected.field.name
                );
            }
        }
    }


    // The pieces start at destination rows 0, 6, 11 and 14, inside bytes of
    // the null masks and boolean values.
    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_batch_into_assembles_row_ranges_of_several_batches_into_one_allocation() {
        assert_pieces_assemble(10, &[(1, 3..9), (0, 1..6), (0, 7..10), (1, 9..10)]).await;
    }

    // Pieces long enough to write whole bytes of the null masks and boolean
    // values across several stack chunks, at unaligned source and destination
    // rows.
    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_batch_into_assembles_long_row_ranges_at_unaligned_rows() {
        assert_pieces_assemble(40_000, &[(1, 3..37_005), (0, 5..30_005), (0, 39_990..40_000)]).await;
    }

    // Two calls each read alternate columns of the same rows. The first call
    // passes over the string column's offsets and values before reading the
    // boolean column.
    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_batch_into_reads_only_the_columns_with_regions() {
        use minarrow::{AAMaker, Arena, TextArray};

        let source: Vec<usize> = (0..10).collect();
        let table = region_table(&source);
        let schema: Vec<Field> = table.schema().iter().map(|field| (**field).clone()).collect();
        let temp = NamedTempFile::new().unwrap();
        let path = temp.path().to_str().unwrap().to_string();
        write_tables_to_file(&path, &[table], schema).await.unwrap();
        let reader = FileTableReader::open(&path).unwrap();

        let rows = 3usize..9usize;
        let n_rows = rows.len();
        let expected = region_table(&rows.clone().collect::<Vec<_>>());
        let text_bytes: usize = rows.clone().filter_map(|row| region_row(row).3).map(|text| text.len()).sum();
        let mask_bytes = n_rows.div_ceil(8);
        let mut arena = Arena::with_capacity(64 * 16 + n_rows * 64 + text_bytes + 64 * 16);
        let mask = |arena: &mut Arena| Some(arena.reserve_slice::<u8>(mask_bytes));
        let dictionary = match &reader.read_batch(0).unwrap().cols[5].array {
            Array::TextArray(TextArray::Categorical32(array)) => Vec64::from(array.unique_values().to_vec()),
            other => panic!("a categorical column, found {other:?}"),
        };
        let mut regions: Vec<Option<AAMaker>> = [
            AAMaker::Primitive { data: arena.reserve_slice::<i32>(n_rows), mask: mask(&mut arena) },
            AAMaker::Primitive { data: arena.reserve_slice::<i64>(n_rows), mask: None },
            AAMaker::Primitive { data: arena.reserve_slice::<f64>(n_rows), mask: mask(&mut arena) },
            AAMaker::String {
                offsets: arena.reserve_slice::<u32>(n_rows + 1),
                data: arena.reserve_slice::<u8>(text_bytes),
                mask: mask(&mut arena),
            },
            AAMaker::Boolean { data: arena.reserve_slice::<u8>(mask_bytes), mask: mask(&mut arena) },
            AAMaker::Categorical { indices: arena.reserve_slice::<u32>(n_rows), mask: None, unique_values: dictionary },
        ]
        .into_iter()
        .map(Some)
        .collect();

        for parity in [0, 1] {
            let mut call: Vec<Option<AAMaker>> =
                regions.iter_mut().enumerate().map(|(column, region)| if column % 2 == parity { region.take() } else { None }).collect();
            reader.read_batch_into(0, rows.clone(), &mut arena, &call, 0).unwrap();
            for (column, region) in call.iter_mut().enumerate() {
                if region.is_some() {
                    regions[column] = region.take();
                }
            }
        }
        let table_schema = reader.schema().to_vec();
        let regions: Vec<AAMaker> = regions.into_iter().flatten().collect();
        let restored = Table::from_arena("regions", &table_schema, arena, regions, n_rows);

        for (restored, expected) in restored.cols.iter().zip(&expected.cols) {
            for row in 0..n_rows {
                let null = |array: &Array| array.null_mask().is_some_and(|mask| !mask.get(row));
                assert_eq!(null(&restored.array), null(&expected.array), "null of {} at row {row}", expected.field.name);
                assert_eq!(
                    restored.array.value_to_string(row),
                    expected.array.value_to_string(row),
                    "{} at row {row}",
                    expected.field.name
                );
            }
        }
    }

    // Builds a table from row ranges of two files, taken out of file order,
    // and compares it with a table built from the same rows.
    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_column_ranges_assembles_one_table_from_pieces_of_several_files() {
        let first_rows: Vec<usize> = (0..10).collect();
        let second_rows: Vec<usize> = (10..15).collect();
        let mut readers = Vec::new();
        let mut temps = Vec::new();
        for rows in [&first_rows, &second_rows] {
            let table = region_table(rows);
            let schema: Vec<Field> = table.schema().iter().map(|field| (**field).clone()).collect();
            let temp = NamedTempFile::new().unwrap();
            let path = temp.path().to_str().unwrap().to_string();
            write_tables_to_file(&path, &[table], schema).await.unwrap();
            readers.push(FileTableReader::open(&path).unwrap());
            temps.push(temp);
        }
        let (first, second) = (&readers[0], &readers[1]);

        // Row ranges in payload order, each a file index and its rows
        let order = [(1usize, 1usize..4usize), (0, 2..9), (1, 0..1)];
        let expected_rows: Vec<usize> =
            order.iter().flat_map(|(file, rows)| rows.clone().map(move |row| file * 10 + row)).collect();
        let expected = region_table(&expected_rows);

        let fields: Vec<Field> = first.schema().iter().map(|field| (**field).clone()).collect();
        let columns: Vec<Vec<(&FileTableReader, usize, Range<usize>)>> = (0..fields.len())
            .map(|column| {
                order
                    .iter()
                    .map(|(file, rows)| (if *file == 0 { first } else { second }, column, rows.clone()))
                    .collect()
            })
            .collect();
        let restored = FileTableReader::read_column_ranges("pieces", &fields, &columns).unwrap();

        assert_eq!(restored.n_rows, expected_rows.len());
        for (restored, expected) in restored.cols.iter().zip(&expected.cols) {
            for row in 0..expected_rows.len() {
                let null = |array: &Array| array.null_mask().is_some_and(|mask| !mask.get(row));
                assert_eq!(null(&restored.array), null(&expected.array), "null of {} at row {row}", expected.field.name);
                assert_eq!(
                    restored.array.value_to_string(row),
                    expected.array.value_to_string(row),
                    "{} at row {row}",
                    expected.field.name
                );
            }
        }
    }

    /// Rows outside the batch and regions too small for the rows are
    /// refused.
    #[cfg(feature = "arena")]
    #[tokio::test]
    async fn read_batch_into_refuses_rows_outside_the_batch_and_small_regions() {
        use minarrow::{AAMaker, Arena};

        let table = Table::new("small".to_string(), Some(vec![FieldArray::from_arr("v", arr_i32![1, 2, 3])]));
        let schema: Vec<Field> = table.schema().iter().map(|field| (**field).clone()).collect();
        let temp = NamedTempFile::new().unwrap();
        let path = temp.path().to_str().unwrap().to_string();
        write_tables_to_file(&path, &[table], schema).await.unwrap();
        let reader = FileTableReader::open(&path).unwrap();

        let mut arena = Arena::with_capacity(256);
        let regions = vec![Some(AAMaker::Primitive { data: arena.reserve_slice::<i32>(2), mask: None })];
        let outside = reader.read_batch_into(0, 2..4, &mut arena, &regions, 0).unwrap_err();
        assert_eq!(outside.kind(), std::io::ErrorKind::InvalidInput);
        let small = reader.read_batch_into(0, 0..3, &mut arena, &regions, 0).unwrap_err();
        assert_eq!(small.kind(), std::io::ErrorKind::InvalidInput);
    }
}
