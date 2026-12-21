// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # Parquet file writer
//!
//! Parquet v2 writer for `minarrow::Table`.
//!
//! Writes one row group per file to any `Write + Seek` destination.
//! Data pages have a fixed maximum row count and include null-count statistics.
//! The writer uses `PLAIN` encoding for ordinary columns, dictionary encoding
//! for categorical columns, and hybrid RLE/bit-packing for levels.
//!
//! The `ARROW:schema` footer entry stores the Arrow schema for readers that
//! support it. The writer represents `Null` columns as optional `INT32`
//! columns with the `UNKNOWN` annotation and no encoded values.
//!
//! Snappy and Zstd require the corresponding features. Nested types,
//! `Duration32`, and `Interval` are unsupported.
//!
//! ## Example
//! ```no_run
//! use std::fs::File;
//! use minarrow::Table;
//! use lightstream::compression::Compression;
//! use lightstream::models::writers::parquet::write_parquet_table;
//!
//! # let table = Table::default();
//! let mut file = File::create("data.parquet").unwrap();
//! write_parquet_table(&table, &mut file, Some(Compression::Zstd)).unwrap();
//! ```

use std::collections::BTreeMap;
use std::io::{Seek, Write};

#[cfg(feature = "datetime")]
use minarrow::{Dt, TemporalArray, TimeUnit};
use minarrow::{Array, ArrowType, Field, NumericArray, Table, TextArray};

use crate::compression::{Compression, compress};
use crate::constants::{PARQUET_ARROW_SCHEMA_KEY, PARQUET_CREATED_BY, PARQUET_MAGIC};
use crate::enums::IPCMessageProtocol;
use crate::error::IoError;
use crate::models::encoders::base64::encode_base64;
use crate::models::encoders::ipc::IPCFrameEncoder;
use crate::models::encoders::ipc::table_encoder::TableEncoder;
#[cfg(feature = "large_string")]
use crate::models::encoders::parquet::data::encode_large_string_plain;
use crate::models::encoders::parquet::data::{
    encode_bool_bitpacked, encode_dictionary_indices_rle, encode_float32_plain, encode_float64_plain, encode_int32_plain,
    encode_int64_plain, encode_string_plain, encode_temporal_plain,
    encode_uint32_as_int32_plain, encode_uint64_as_int64_plain,
};
use crate::models::encoders::parquet::metadata::{
    ColumnChunkMeta, ColumnMetadata, DataPageHeaderV2, DictionaryPageHeader, FileMetaData,
    PageHeader, PageType, RowGroupMeta, SchemaElement, Statistics,
};
use crate::models::frames::ipc_message::IPCFrame;
use crate::models::types::parquet::ParquetLogicalType::{self};
use crate::traits::frame_encoder::FrameEncoder;
use crate::models::types::parquet::{
    ParquetEncoding, ParquetPhysicalType, arrow_type_to_parquet, temporal_unit_scale,
};

// Chunk size for page splitting
pub const PARQUET_PAGE_CHUNK_SIZE: usize = 32_768;

/// Writes a [`Table`] to `out` in Parquet v2 format.
///
/// Column metadata records the dictionary page and first data page offsets.
/// Page statistics contain the null count for that page.
///
/// The `ARROW:schema` footer entry preserves Arrow types and field metadata.
/// With `table_metadata` enabled, it also stores table metadata. The writer
/// omits the entry if IPC cannot encode the schema.
pub fn write_parquet_table<W: Write + Seek>(
    table: &Table,
    mut out: W,
    compression: Option<Compression>,
) -> Result<(), IoError> {
    // file-header magic
    out.write_all(PARQUET_MAGIC)?;

    // schema - the flattened list opens with a root group element carrying
    // the leaf column count, followed by one leaf element per column. pyarrow
    // requires the root group's num_children to reconstruct the schema tree.
    let mut schema: Vec<SchemaElement> = Vec::with_capacity(table.cols.len() + 1);
    schema.push(SchemaElement {
        name: "schema".into(),
        repetition_type: 0,
        type_: None,
        converted_type: None,
        type_length: None,
        precision: None,
        scale: None,
        field_id: None,
        num_children: Some(table.cols.len() as i32),
        logical_type: None,
    });
    for (i, c) in table.cols.iter().enumerate() {
        // REQUIRED columns have no definition levels and cannot store nulls.
        if !c.field.nullable && c.field.dtype != ArrowType::Null && c.array.null_count() > 0 {
            return Err(IoError::InputDataError(format!(
                "column '{}' holds {} null(s), and its field is not nullable",
                c.field.name,
                c.array.null_count()
            )));
        }
        let (physical, logical) = arrow_type_to_parquet(&c.field.dtype)?;
        let (precision, scale, type_length) = decimal_schema_fields(&logical, physical);
        // Parquet requires an optional field to represent an all-null column.
        let optional = c.field.nullable || c.field.dtype == ArrowType::Null;
        schema.push(SchemaElement {
            name: c.field.name.clone(),
            repetition_type: if optional { 1 } else { 0 }, // OPTIONAL / REQUIRED
            type_: Some(physical),
            converted_type: logical_to_converted(&logical),
            logical_type: Some(logical),
            type_length,
            precision,
            scale,
            field_id: Some(i as i32),
            num_children: None,
        });
    }

    // accumulators
    let mut row_groups = Vec::new();
    let mut columns_meta = Vec::new();
    let mut offset = PARQUET_MAGIC.len() as i64; // running file offset

    let n_rows = table.n_rows;
    let n_rows_i64 = n_rows as i64;

    // Column loop, multi-page support
    for col in &table.cols {
        // Temporal columns are stored in the unit and width of their Parquet
        // annotation, so their values may need scaling or narrowing on the
        // way out. Every other type is stored as-is.
        let (phys, _) = arrow_type_to_parquet(&col.field.dtype)?;
        let temporal = match &col.field.dtype {
            #[cfg(feature = "datetime")]
            ArrowType::DateTime(
                Dt::Date32
                | Dt::Date64
                | Dt::Timestamp(_, _)
                | Dt::Time32(_)
                | Dt::Time64(_),
            ) => true,
            _ => false,
        };
        let (unit_mul, unit_div) = temporal_unit_scale(&col.field.dtype);
        let encode_temporal32 = |data: &[i32], out: &mut Vec<u8>| {
            encode_temporal_plain(data, unit_mul, unit_div, phys, out)
        };
        let encode_temporal64 = |data: &[i64], out: &mut Vec<u8>| {
            encode_temporal_plain(data, unit_mul, unit_div, phys, out)
        };

        let mut dictionary_page_offset = None;
        let mut encodings = vec![ParquetEncoding::Plain];

        // The column chunk's total sizes cover every page's header and body,
        // including the dictionary page, per the Parquet spec. Readers that
        // slice the chunk by total_compressed_size rely on the header bytes
        // being counted here.
        let mut total_uncompressed_size = 0i64;
        let mut total_compressed_size = 0i64;

        // Dictionary support
        if is_dictionary(&col.array) {
            let dict_offset_before = out.stream_position()?;
            match &col.array {
                Array::TextArray(TextArray::Categorical32(a)) => {
                    let (dict_uncomp, dict_comp) = write_dictionary_page(
                        &mut out,
                        &mut offset,
                        a.unique_values().iter().map(|s| s.as_bytes()),
                        compression,
                    )?;
                    total_uncompressed_size += dict_uncomp;
                    total_compressed_size += dict_comp;
                }
                #[cfg(feature = "default_categorical_8")]
                Array::TextArray(TextArray::Categorical8(a)) => {
                    let (dict_uncomp, dict_comp) = write_dictionary_page(
                        &mut out,
                        &mut offset,
                        a.unique_values().iter().map(|s| s.as_bytes()),
                        compression,
                    )?;
                    total_uncompressed_size += dict_uncomp;
                    total_compressed_size += dict_comp;
                }
                #[cfg(feature = "extended_categorical")]
                Array::TextArray(TextArray::Categorical16(a)) => {
                    let (dict_uncomp, dict_comp) = write_dictionary_page(
                        &mut out,
                        &mut offset,
                        a.unique_values().iter().map(|s| s.as_bytes()),
                        compression,
                    )?;
                    total_uncompressed_size += dict_uncomp;
                    total_compressed_size += dict_comp;
                }
                #[cfg(feature = "extended_categorical")]
                Array::TextArray(TextArray::Categorical64(a)) => {
                    let (dict_uncomp, dict_comp) = write_dictionary_page(
                        &mut out,
                        &mut offset,
                        a.unique_values().iter().map(|s| s.as_bytes()),
                        compression,
                    )?;
                    total_uncompressed_size += dict_uncomp;
                    total_compressed_size += dict_comp;
                }
                _ => {}
            }
            dictionary_page_offset = Some(dict_offset_before as i64);
            encodings.insert(0, ParquetEncoding::RleDictionary);
            offset = out.stream_position()? as i64;
        }

        // Data page chunking. A Null column uses the table's row count,
        // because `Array::Null` does not record a length.
        let n = if matches!(col.array, Array::Null) { n_rows } else { col.len() };
        let mut col_num_values = 0i64;

        let mut recorded_data_page_offset: Option<i64> = None;

        // Write an empty data page to provide a valid column chunk offset.
        for start in (0..n.max(1)).step_by(PARQUET_PAGE_CHUNK_SIZE) {
            let end = usize::min(start + PARQUET_PAGE_CHUNK_SIZE, n);
            let len = end - start;

            // rep / def levels for this chunk. Every row of a Null column is
            // null.
            let def_levels = match &col.array {
                Array::Null => vec![false; len],
                _ => col.array.null_mask().map_or_else(
                    || vec![true; len],
                    |mask| (start..end).map(|i| mask.get(i)).collect(),
                ),
            };
            let has_nulls = def_levels.iter().any(|&v| !v);
            let mut values_raw = Vec::new();

            // Encode a fixed-width slice for this page. The Parquet value
            // section holds non-null values only, so null slots are dropped
            // before encoding.
            macro_rules! encode_valid {
                ($encode:ident, $data:expr) => {
                    if has_nulls {
                        let valid: Vec<_> = $data
                            .iter()
                            .zip(&def_levels)
                            .filter(|(_, valid)| **valid)
                            .map(|(v, _)| *v)
                            .collect();
                        $encode(&valid[..], &mut values_raw)
                    } else {
                        $encode($data, &mut values_raw)
                    }
                };
            }

            // encode the raw values for this slice
            match &col.array {
                Array::NumericArray(n) => match n {
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::Int8(a) => {
                        encode_valid!(encode_int32_plain, &a.data[start..end])
                    }
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::Int16(a) => {
                        encode_valid!(encode_int32_plain, &a.data[start..end])
                    }
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::UInt8(a) => {
                        encode_valid!(encode_int32_plain, &a.data[start..end])
                    }
                    #[cfg(feature = "extended_numeric_types")]
                    NumericArray::UInt16(a) => {
                        encode_valid!(encode_int32_plain, &a.data[start..end])
                    }
                    NumericArray::Int32(a) if temporal => {
                        encode_valid!(encode_temporal32, &a.data[start..end])?
                    }
                    NumericArray::Int32(a) => {
                        encode_valid!(encode_int32_plain, &a.data[start..end])
                    }
                    NumericArray::UInt32(a) => {
                        encode_valid!(encode_uint32_as_int32_plain, &a.data[start..end])
                    }
                    NumericArray::Int64(a) if temporal => {
                        encode_valid!(encode_temporal64, &a.data[start..end])?
                    }
                    NumericArray::Int64(a) => {
                        encode_valid!(encode_int64_plain, &a.data[start..end])
                    }
                    NumericArray::UInt64(a) => {
                        encode_valid!(encode_uint64_as_int64_plain, &a.data[start..end])
                    }
                    NumericArray::Float32(a) => {
                        encode_valid!(encode_float32_plain, &a.data[start..end])
                    }
                    NumericArray::Float64(a) => {
                        encode_valid!(encode_float64_plain, &a.data[start..end])
                    }
                    #[cfg(feature = "decimal")]
                    NumericArray::Decimal32(a) => {
                        encode_valid!(encode_int32_plain, &a.data[start..end])
                    }
                    #[cfg(feature = "decimal")]
                    NumericArray::Decimal64(a) => {
                        encode_valid!(encode_int64_plain, &a.data[start..end])
                    }
                    #[cfg(feature = "decimal")]
                    NumericArray::Decimal128(a) => {
                        let slice = &a.data[start..end];
                        if has_nulls {
                            for (v, valid) in slice.iter().zip(&def_levels) {
                                if *valid {
                                    values_raw.extend_from_slice(&v.to_be_bytes());
                                }
                            }
                        } else {
                            for v in slice {
                                values_raw.extend_from_slice(&v.to_be_bytes());
                            }
                        }
                    }
                    _ => return Err(IoError::UnsupportedType("numeric".into())),
                },
                Array::BooleanArray(a) => {
                    encode_bool_bitpacked(
                        &a.data.slice_clone(start, end - start),
                        a.null_mask
                            .as_ref()
                            .map(|m| m.slice_clone(start, end - start))
                            .as_ref(),
                        len,
                        &mut values_raw,
                    );
                }
                Array::TextArray(TextArray::String32(a)) => encode_string_plain(
                    &a.offsets[start..=end],
                    &a.data,
                    a.null_mask
                        .as_ref()
                        .map(|m| m.slice_clone(start, end - start))
                        .as_ref(),
                    len,
                    &mut values_raw,
                )?,
                #[cfg(feature = "large_string")]
                Array::TextArray(TextArray::String64(a)) => encode_large_string_plain(
                    &a.offsets[start..=end],
                    &a.data,
                    a.null_mask
                        .as_ref()
                        .map(|m| m.slice_clone(start, end - start))
                        .as_ref(),
                    len,
                    &mut values_raw,
                )?,
                #[cfg(feature = "datetime")]
                Array::TemporalArray(TemporalArray::Datetime32(a)) => {
                    encode_valid!(encode_temporal32, &a.data[start..end])?
                }
                #[cfg(feature = "datetime")]
                Array::TemporalArray(TemporalArray::Datetime64(a)) => {
                    encode_valid!(encode_temporal64, &a.data[start..end])?
                }
                Array::TextArray(TextArray::Categorical32(a)) => {
                    encode_valid!(encode_dictionary_indices_rle, &a.data[start..end])?
                }
                #[cfg(feature = "default_categorical_8")]
                Array::TextArray(TextArray::Categorical8(a)) => {
                    encode_valid!(encode_dictionary_indices_rle, &a.data[start..end])?
                }
                #[cfg(feature = "extended_categorical")]
                Array::TextArray(TextArray::Categorical16(a)) => {
                    encode_valid!(encode_dictionary_indices_rle, &a.data[start..end])?
                }
                #[cfg(feature = "extended_categorical")]
                Array::TextArray(TextArray::Categorical64(a)) => {
                    encode_valid!(encode_dictionary_indices_rle, &a.data[start..end])?
                }
                // A Null column has definition levels only and no value section.
                Array::Null => {}
                _ => return Err(IoError::UnsupportedType(format!("array {:?}", col.array))),
            }

            let def_buf = encode_levels_rle(&def_levels);
            let rep_buf = encode_levels_rle(&vec![false; len]);

            let rep_len = rep_buf.len();
            let def_len = def_buf.len();

            // Compress values when a codec is selected; otherwise the raw
            // bytes are the page's value payload directly.
            let values_compressed = match compression {
                Some(c) => Some(compress(&values_raw, c)?),
                None => None,
            };
            let values_on_wire: &[u8] = values_compressed.as_deref().unwrap_or(&values_raw);
            let compressed_page_size = rep_len + def_len + values_on_wire.len();
            let uncompressed_page_size = rep_len + def_len + values_raw.len();

            // assemble page body
            let mut page_body = Vec::with_capacity(compressed_page_size);
            page_body.extend_from_slice(&rep_buf);
            page_body.extend_from_slice(&def_buf);
            page_body.extend_from_slice(values_on_wire);

            // per-page statistics. This only supports null_count at the present time.
            let stats = Statistics {
                null_count: Some(def_levels.iter().filter(|&&v| !v).count() as i64),
                distinct_count: None,
                min: None,
                max: None,
            };

            // page header
            let header_offset = out.stream_position()? as i64;

            let mut header_buf = Vec::new();
            PageHeader {
                type_: PageType::DataPageV2,
                uncompressed_page_size: uncompressed_page_size as i32,
                compressed_page_size: compressed_page_size as i32,
                data_page_header: None,
                dictionary_page_header: None,
                data_page_header_v2: Some(DataPageHeaderV2 {
                    num_rows: len as i32,
                    num_nulls: def_levels.iter().filter(|&&v| !v).count() as i32,
                    // num_values counts every row of the page, nulls included.
                    num_values: len as i32,
                    encoding: if is_dictionary(&col.array) {
                        ParquetEncoding::RleDictionary
                    } else {
                        ParquetEncoding::Plain
                    },
                    definition_levels_byte_length: def_buf.len() as i32,
                    repetition_levels_byte_length: rep_buf.len() as i32,
                    is_compressed: compression.is_some(),
                    statistics: Some(stats.clone()),
                }),
            }
            .write(&mut header_buf)?;
            out.write_all(&header_buf)?;
            out.write_all(&page_body)?;

            offset = out.stream_position()? as i64;

            if recorded_data_page_offset.is_none() {
                recorded_data_page_offset = Some(header_offset);
            }

            // The page header bytes count towards both chunk totals.
            let header_len = header_buf.len() as i64;
            col_num_values += len as i64;
            total_uncompressed_size += header_len + uncompressed_page_size as i64;
            total_compressed_size += header_len + compressed_page_size as i64;
        }

        // column-chunk metadata
        let first_data = recorded_data_page_offset.expect("at least one data page must be emitted");
        columns_meta.push(ColumnChunkMeta {
            file_offset: first_data,
            meta_data: ColumnMetadata {
                type_: phys,
                encodings: encodings.clone(),
                path_in_schema: vec![col.field.name.clone()],
                codec: match compression {
                    None => 0,
                    #[cfg(feature = "snappy")]
                    Some(Compression::Snappy) => 1,
                    #[cfg(feature = "zstd")]
                    Some(Compression::Zstd) => 6,
                },
                num_values: col_num_values,
                total_uncompressed_size,
                total_compressed_size,
                data_page_offset: first_data,
                dictionary_page_offset,
                statistics: None,
            },
        });
    }

    // Row-group + footer
    let total_byte_size = offset - (PARQUET_MAGIC.len() as i64);
    row_groups.push(RowGroupMeta {
        columns: columns_meta,
        total_byte_size,
        num_rows: n_rows_i64,
    });

    // Store the framed IPC schema message as base64 when schema encoding succeeds.
    let mut encoder = TableEncoder::<Vec<u8>>::new(
        table.cols.iter().map(|col| arrow_schema_field(&col.field)).collect(),
        IPCMessageProtocol::Stream,
        None,
    );
    #[cfg(feature = "table_metadata")]
    {
        encoder.schema_metadata = table.metadata().clone();
    }
    let arrow_schema = encoder.encode_schema().and_then(|meta| {
        let frame = IPCFrame {
            meta: &meta,
            body: &[],
            protocol: IPCMessageProtocol::Stream,
            is_first: true,
            is_last: false,
            footer_bytes: None,
        };
        IPCFrameEncoder::encode::<Vec<u8>>(&mut 0, &frame)
    });

    FileMetaData {
        version: 2,
        schema,
        num_rows: n_rows_i64,
        row_groups,
        key_value_metadata: arrow_schema.ok().map(|(framed, _)| {
            BTreeMap::from([(PARQUET_ARROW_SCHEMA_KEY.to_string(), encode_base64(&framed))])
        }),
        created_by: Some(PARQUET_CREATED_BY.into()),
    }
    .write(&mut out)?;

    Ok(())
}

// Helpers

/// Returns `field` with the Arrow time type of its stored Parquet column.
///
/// Parquet stores TIME(MILLIS) as INT32 and TIME(MICROS) and TIME(NANOS) as
/// INT64, and the writer converts time values to that width. The recorded
/// type therefore follows the unit: `Time32` for seconds and milliseconds,
/// and `Time64` for microseconds and nanoseconds.
fn arrow_schema_field(field: &Field) -> Field {
    #[cfg(feature = "datetime")]
    if let ArrowType::DateTime(Dt::Time32(unit) | Dt::Time64(unit)) = &field.dtype {
        let dt = match unit {
            TimeUnit::Seconds | TimeUnit::Milliseconds => Dt::Time32(*unit),
            _ => Dt::Time64(*unit),
        };
        return Field { dtype: ArrowType::DateTime(dt), ..field.clone() };
    }
    field.clone()
}

/// Extract precision, scale, and type_length for decimal schema elements.
/// Non-decimal types return `(None, None, None)`.
fn decimal_schema_fields(
    logical: &ParquetLogicalType,
    #[allow(unused_variables)] physical: ParquetPhysicalType,
) -> (Option<i32>, Option<i32>, Option<i32>) {
    #[cfg(feature = "decimal")]
    if let ParquetLogicalType::Decimal { precision, scale } = logical {
        let type_length = if matches!(physical, ParquetPhysicalType::FixedLenByteArray) {
            Some(16)
        } else {
            None
        };
        return (Some(*precision as i32), Some(*scale as i32), type_length);
    }
    let _ = logical;
    (None, None, None)
}

/// Add a dictionary page and return its uncompressed and compressed byte
/// contributions to the column chunk totals, each including the page header.
fn write_dictionary_page<'a, W, I>(
    out: &mut W,
    offset: &mut i64,
    values: I,
    compression: Option<Compression>,
) -> Result<(i64, i64), IoError>
where
    W: Write + Seek,
    I: IntoIterator<Item = &'a [u8]>,
{
    // 1) Serialise dictionary entries (length‐prefixed)
    let mut raw = Vec::new();
    let mut entry_count = 0i32;
    for v in values {
        let len = v.len() as u32;
        raw.extend_from_slice(&len.to_le_bytes());
        raw.extend_from_slice(v);
        entry_count += 1;
    }

    // 2) Compress the dictionary payload when a codec is selected.
    let compressed = match compression {
        Some(c) => Some(compress(&raw, c)?),
        None => None,
    };
    let body_on_wire: &[u8] = compressed.as_deref().unwrap_or(&raw);

    // 3) Write the header
    let mut header_buf = Vec::new();
    PageHeader {
        type_: PageType::DictionaryPage,
        uncompressed_page_size: raw.len() as i32,
        compressed_page_size: body_on_wire.len() as i32,
        data_page_header: None,
        dictionary_page_header: Some(DictionaryPageHeader {
            num_values: entry_count,
            encoding: ParquetEncoding::Plain,
            is_sorted: None,
        }),
        data_page_header_v2: None,
    }
    .write(&mut header_buf)?;
    out.write_all(&header_buf)?;
    *offset = out.stream_position()? as i64;

    // 4) Write the page body (compressed or raw).
    out.write_all(body_on_wire)?;
    *offset = out.stream_position()? as i64;

    let header_len = header_buf.len() as i64;
    Ok((
        header_len + raw.len() as i64,
        header_len + body_on_wire.len() as i64,
    ))
}

/// true if the array is a (categorical) dictionary array.
#[cfg(feature = "extended_categorical")]
fn is_dictionary(arr: &Array) -> bool {
    matches!(
        arr,
        Array::TextArray(
            TextArray::Categorical8(_)
                | TextArray::Categorical16(_)
                | TextArray::Categorical32(_)
                | TextArray::Categorical64(_)
        )
    )
}

/// true if the array is a (categorical) dictionary array.
#[cfg(all(
    feature = "default_categorical_8",
    not(feature = "extended_categorical")
))]
fn is_dictionary(arr: &Array) -> bool {
    matches!(
        arr,
        Array::TextArray(TextArray::Categorical8(_) | TextArray::Categorical32(_))
    )
}

/// true if the array is a (categorical) dictionary array.
#[cfg(not(any(feature = "default_categorical_8", feature = "extended_categorical")))]
fn is_dictionary(arr: &Array) -> bool {
    matches!(arr, Array::TextArray(TextArray::Categorical32(_)))
}

/// Encode levels (rep or def) with RLE/BitPacked hybrid, bit-width = 1.
///
/// We choose a **single RLE run** when all values are identical; otherwise
/// we fall back to emitting *one* bit-packed run (multiples of 8, padded).
pub fn encode_levels_rle(levels: &[bool]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);

    // Empty pages have no levels to encode.
    if levels.is_empty() {
        return out;
    }

    // Check for single-value run
    if levels.iter().all(|&b| b == levels[0]) {
        // RLE header = run_len << 1
        let header = (levels.len() as u64) << 1; // LSB = 0 -> RLE
        write_uleb128(header, &mut out);
        out.push(levels[0] as u8); // 1-byte value (bit-width = 1)
        return out;
    }

    // Bit-packed path
    let padded_len = levels.len().div_ceil(8) * 8;
    let groups = padded_len / 8;
    let header = ((groups as u64) << 1) | 1; // LSB = 1 -> bit-packed
    write_uleb128(header, &mut out);

    for g in 0..groups {
        let mut byte = 0u8;
        for bit in 0..8 {
            let idx = g * 8 + bit;
            if idx < levels.len() && levels[idx] {
                byte |= 1 << bit;
            }
        }
        out.push(byte);
    }
    out
}

/// write unsigned LEB128
fn write_uleb128(mut v: u64, o: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            o.push(b);
            break;
        }
        o.push(b | 0x80);
    }
}

/// Convert logical-type enum to legacy ConvertedType id for compatibility.
///
/// Ids follow parquet.thrift ConvertedType: UTF8=0, DATE=6, TIME_MILLIS=7,
/// TIME_MICROS=8, TIMESTAMP_MILLIS=9, TIMESTAMP_MICROS=10, UINT_8..UINT_64=
/// 11..14, INT_8..INT_64=15..18. Date64 has no ConvertedType and is left
/// unannotated.
fn logical_to_converted(log: &ParquetLogicalType) -> Option<i32> {
    Some(match log {
        ParquetLogicalType::Utf8 => 0,
        #[cfg(feature = "datetime")]
        ParquetLogicalType::Date32 => 6,
        // The legacy TIMESTAMP converted types mean UTC instants, so a local
        // timestamp carries only its LogicalType.
        #[cfg(feature = "datetime")]
        ParquetLogicalType::TimestampMillis { utc: true } => 9,
        #[cfg(feature = "datetime")]
        ParquetLogicalType::TimestampMicros { utc: true } => 10,
        #[cfg(feature = "datetime")]
        ParquetLogicalType::TimeMillis => 7,
        #[cfg(feature = "datetime")]
        ParquetLogicalType::TimeMicros => 8,
        ParquetLogicalType::IntType {
            bit_width: 8,
            is_signed: false,
        } => 11,
        ParquetLogicalType::IntType {
            bit_width: 16,
            is_signed: false,
        } => 12,
        ParquetLogicalType::IntType {
            bit_width: 32,
            is_signed: false,
        } => 13,
        ParquetLogicalType::IntType {
            bit_width: 64,
            is_signed: false,
        } => 14,
        ParquetLogicalType::IntType {
            bit_width: 8,
            is_signed: true,
        } => 15,
        ParquetLogicalType::IntType {
            bit_width: 16,
            is_signed: true,
        } => 16,
        ParquetLogicalType::IntType {
            bit_width: 32,
            is_signed: true,
        } => 17,
        ParquetLogicalType::IntType {
            bit_width: 64,
            is_signed: true,
        } => 18,
        #[cfg(feature = "decimal")]
        ParquetLogicalType::Decimal { .. } => 5,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    // encode_levels_rle

    #[test]
    fn levels_all_true_single_rle_run() {
        let levels = vec![true; 10]; // len = 10
        let buf = super::encode_levels_rle(&levels);
        // RLE header = len << 1 (=20)  => 0x14, value-byte = 0x01
        assert_eq!(buf, &[0x14, 0x01]);
    }

    #[test]
    fn levels_all_false_single_rle_run() {
        let levels = vec![false; 5]; // len = 5
        let buf = super::encode_levels_rle(&levels);
        // header = 10 (0x0A), value-byte = 0x00
        assert_eq!(buf, &[0x0A, 0x00]);
    }

    #[test]
    fn levels_mixed_bitpacked_exact_group() {
        // 8 levels: 1 0 1 0 1 0 1 0  -> byte 0b01010101 = 0x55
        let levels = [true, false, true, false, true, false, true, false];
        let buf = super::encode_levels_rle(&levels);
        assert_eq!(buf, &[0x03, 0x55]); // header 0x03 (= groups=1, bit-packed), data
    }

    #[test]
    fn levels_mixed_bitpacked_with_padding() {
        // 3 levels, padded to 8 in bit-packed encoder
        let levels = [true, false, false];
        // Expected: header 0x03 (1 group), byte = 0b00000001 = 0x01
        let buf = super::encode_levels_rle(&levels);
        assert_eq!(buf, &[0x03, 0x01]);
    }
}
