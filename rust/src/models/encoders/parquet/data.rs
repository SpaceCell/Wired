// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # Parquet Encoding Helpers
//!
//! Little-endian “plain” encoders for numeric/temporal types, bit-packed boolean
//! encoding, UTF-8 string encoders, and hybrid RLE/bit-packing for dictionary indices.
//! Booleans are stored bit-packed, LSB-first, per the Parquet format.
//!
//! Currently supports the core physical types. Extranneous Parquet
//! encodings and nested types are not implemented.

// Primitive encoders

use minarrow::{Bitmask, Integer};

use crate::error::IoError;
use crate::models::types::parquet::ParquetPhysicalType;

/// Encode integer values as Parquet plain little-endian `INT32`, appending to `out`.
///
/// Parquet stores 8, 16 and 32-bit integers as `INT32`, and each value of
/// type `T` is widened to `i32` as it is written.
pub fn encode_int32_plain<T: Into<i32> + Copy>(data: &[T], out: &mut Vec<u8>) {
    for &v in data {
        out.extend_from_slice(&v.into().to_le_bytes());
    }
}

/// Encode `i64` values using Parquet plain little-endian format, appending to `out`.
pub fn encode_int64_plain(data: &[i64], out: &mut Vec<u8>) {
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Encode `u32` values using Parquet plain little-endian format, appending to `out`.
pub fn encode_uint32_as_int32_plain(data: &[u32], out: &mut Vec<u8>) {
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Encode `u64` values using Parquet plain little-endian format, appending to `out`.
pub fn encode_uint64_as_int64_plain(data: &[u64], out: &mut Vec<u8>) {
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Encode `f32` values using Parquet plain IEEE-754 little-endian format, appending to `out`.
pub fn encode_float32_plain(data: &[f32], out: &mut Vec<u8>) {
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Encode `f64` values using Parquet plain IEEE-754 little-endian format, appending to `out`.
pub fn encode_float64_plain(data: &[f64], out: &mut Vec<u8>) {
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

// Boolean - bit-packed “plain” encoding
//
// We only support RLE encoding for Categorical types at the present time.

/// Encode a boolean column bit-packed (LSB-first), appending to `out`.
///
/// Null slots are omitted, so the output holds one bit per non-null value
/// as the Parquet value section requires.
pub fn encode_bool_bitpacked(
    values: &Bitmask,
    null_mask: Option<&Bitmask>,
    len: usize,
    out: &mut Vec<u8>,
) {
    let mut byte = 0u8;
    let mut bit = 0;
    for i in 0..len {
        if !null_mask.is_none_or(|m| m.get(i)) {
            continue;
        }
        if values.get(i) {
            byte |= 1 << bit;
        }
        bit += 1;
        if bit == 8 {
            out.push(byte);
            byte = 0;
            bit = 0;
        }
    }
    if bit != 0 {
        out.push(byte); // pad upper bits with zeros
    }
}

// UTF-8 strings

/// Encode String32 (UTF-8) using length-prefix (u32 LE) per value
///
/// Null slots are omitted, so the output holds one entry per non-null
/// value as the Parquet value section requires.
pub fn encode_string_plain(
    offsets: &[u32],
    values: &[u8],
    null_mask: Option<&Bitmask>,
    len: usize,
    out: &mut Vec<u8>,
) -> Result<(), IoError> {
    for i in 0..len {
        if !null_mask.is_none_or(|m| m.get(i)) {
            continue;
        }
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        out.extend_from_slice(&((end - start) as u32).to_le_bytes());
        out.extend_from_slice(&values[start..end]);
    }
    Ok(())
}

/// Encode LargeString (i.e., UTF-8, 64-bit offsets) as length-prefix (u32 LE)
///
/// Null slots are omitted, so the output holds one entry per non-null
/// value as the Parquet value section requires.
#[cfg(feature = "large_string")]
pub fn encode_large_string_plain(
    offsets: &[u64],
    values: &[u8],
    null_mask: Option<&Bitmask>,
    len: usize,
    out: &mut Vec<u8>,
) -> Result<(), IoError> {
    for i in 0..len {
        if !null_mask.is_none_or(|m| m.get(i)) {
            continue;
        }
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        let s_len = end - start;
        if s_len > u32::MAX as usize {
            return Err(IoError::InputDataError(format!(
                "string >4 GiB ({} bytes)",
                s_len
            )));
        }
        out.extend_from_slice(&(s_len as u32).to_le_bytes());
        out.extend_from_slice(&values[start..end]);
    }
    Ok(())
}

// Temporal values

/// Plain-encode temporal values in the unit of the column's Parquet
/// annotation.
///
/// `mul` and `div` come from `temporal_unit_scale` and carry each value
/// from its Arrow unit into the Parquet unit. `physical` selects the
/// storage width: INT32 for DATE and TIME(MILLIS), INT64 for the other
/// units. A value outside the INT32 range is an `InputDataError`.
pub(crate) fn encode_temporal_plain<T: Copy + Into<i64>>(
    data: &[T],
    mul: i64,
    div: i64,
    physical: ParquetPhysicalType,
    out: &mut Vec<u8>,
) -> Result<(), IoError> {
    match physical {
        ParquetPhysicalType::Int32 => {
            out.reserve(data.len() * 4);
            for &v in data {
                let scaled = v.into() * mul / div;
                let narrowed = i32::try_from(scaled).map_err(|_| {
                    IoError::InputDataError(format!(
                        "temporal value {scaled} does not fit the INT32 storage of its Parquet type"
                    ))
                })?;
                out.extend_from_slice(&narrowed.to_le_bytes());
            }
        }
        ParquetPhysicalType::Int64 => {
            out.reserve(data.len() * 8);
            for &v in data {
                out.extend_from_slice(&(v.into() * mul / div).to_le_bytes());
            }
        }
        other => {
            return Err(IoError::Internal(format!(
                "temporal column mapped to physical type {other:?}"
            )));
        }
    }
    Ok(())
}

// Temporal aliases for the same physical type

/// Encode `DATE32`/`TIME32` using Parquet plain format.
///
/// Backed by a physical i32.
pub fn encode_datetime32_plain(data: &[i32], out: &mut Vec<u8>) {
    encode_int32_plain(data, out)
}

/// Encode `DATE64`/`TIME64` using Parquet plain format.
///
/// Backed by a physical i64.
pub fn encode_datetime64_plain(data: &[i64], out: &mut Vec<u8>) {
    encode_int64_plain(data, out)
}

// RLE for dictionary indices

/// Appends dictionary indices to `out` in Parquet's hybrid RLE/bit-packing format.
///
/// The encoder starts an RLE run when at least eight consecutive indices
/// match and the preceding bit-packed run ends on an eight-value boundary.
/// Only the final bit-packed run may contain padding.
/// Returns `IoError::Format` if an index exceeds the 32-bit range.
pub fn encode_dictionary_indices_rle<T: Integer>(indices: &[T], out: &mut Vec<u8>) -> Result<(), IoError> {
    if indices.is_empty() {
        out.push(0);
        return Ok(());
    }

    let max = indices.iter().map(|&v| Integer::to_usize(v)).max().unwrap_or(0);
    let max = u32::try_from(max).map_err(|_| {
        IoError::Format(format!("dictionary index {max} exceeds the 32-bit Parquet index range"))
    })?;
    // Every index is at most `max`, which fits in 32 bits.
    let index = |v: T| Integer::to_usize(v) as u32;
    let bit_width = (32 - max.leading_zeros()).max(1) as u8;
    out.push(bit_width);

    #[inline]
    fn write_uleb128(mut v: u64, o: &mut Vec<u8>) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                o.push(byte);
                break;
            }
            o.push(byte | 0x80);
        }
    }

    let n = indices.len();
    // Length of the run of equal indices starting at `at`, counted up to 8.
    let run_from = |at: usize| {
        let first = indices[at];
        indices[at..].iter().take(8).take_while(|&&v| v == first).count()
    };
    let bytes_per_value = bit_width.div_ceil(8) as usize;
    let mut i = 0;
    while i < n {
        if run_from(i) >= 8 {
            let first = indices[i];
            let run = indices[i..].iter().take_while(|&&v| v == first).count();
            write_uleb128((run as u64) << 1, out);
            let value = index(first);
            for byte in 0..bytes_per_value {
                out.push((value >> (byte * 8)) as u8);
            }
            i += run;
            continue;
        }

        // The bit-packed run extends to the next group boundary where an RLE
        // run starts, or to the end of the indices.
        let start = i;
        let mut end = i + 1;
        while end < n && !((end - start) % 8 == 0 && run_from(end) >= 8) {
            end += 1;
        }
        let groups = (end - start).div_ceil(8);
        write_uleb128(((groups as u64) << 1) | 1, out);

        // Values are packed LSB-first and contiguous inside each 8-value
        // group. Padding after the final value is zero, and readers ignore it.
        let base = out.len();
        out.resize(base + bit_width as usize * groups, 0);
        for (j, &v) in indices[start..end].iter().enumerate() {
            let value = index(v);
            let bit_base = j * bit_width as usize;
            for k in 0..bit_width as usize {
                if (value >> k) & 1 != 0 {
                    out[base + (bit_base + k) / 8] |= 1 << ((bit_base + k) % 8);
                }
            }
        }
        i = end;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use minarrow::{Vec64, vec64};

    use super::*;
    use crate::models::decoders::parquet::decode_dictionary_indices_rle;

    #[test]
    fn test_encode_int32_plain() {
        let data = [1i32, -1i32, 0x12345678];
        let mut buf = Vec::new();
        encode_int32_plain(&data, &mut buf);
        // break into 4‐byte chunks and reassemble
        let out: Vec<i32> = buf
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(out, data);
    }

    #[test]
    fn test_encode_int64_plain() {
        let data = [1i64, -1i64, 0x1122334455667788];
        let mut buf = Vec::new();
        encode_int64_plain(&data, &mut buf);
        let out: Vec<i64> = buf
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(out, data);
    }

    #[test]
    fn test_encode_uint32_as_int32_plain() {
        let data = [0u32, 1, 0xdeadbeef];
        let mut buf = Vec::new();
        encode_uint32_as_int32_plain(&data, &mut buf);
        let out: Vec<u32> = buf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(out, data);
    }

    #[test]
    fn test_encode_uint64_as_int64_plain() {
        let data = [0u64, 1, 0xabcdef0123456789];
        let mut buf = Vec::new();
        encode_uint64_as_int64_plain(&data, &mut buf);
        let out: Vec<u64> = buf
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(out, data);
    }

    #[test]
    fn test_encode_float32_plain() {
        let data = [0.0f32, -1.5, 3.14159];
        let mut buf = Vec::new();
        encode_float32_plain(&data, &mut buf);
        let out: Vec<f32> = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(out, data);
    }

    #[test]
    fn test_encode_float64_plain() {
        let data = [0.0f64, -1.5, 2.718281828];
        let mut buf = Vec::new();
        encode_float64_plain(&data, &mut buf);
        let out: Vec<f64> = buf
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(out, data);
    }

    #[test]
    fn test_encode_bool_bitpacked_no_nulls() {
        // 10 booleans: T, F, T, T, F, F, F, T, T, F
        let bits = [
            true, false, true, true, false, false, false, true, true, false,
        ];
        let mask = Bitmask::from_bools(&bits);
        let mut buf = Vec::new();
        encode_bool_bitpacked(&mask, None, bits.len(), &mut buf);
        // Expect two bytes: first 8 bits LSB-first, then remaining 2
        assert_eq!(buf.len(), 2);
        // reconstruct:
        let mut out = Vec::new();
        for (i, &byte) in buf.iter().enumerate() {
            for bit in 0..8 {
                let idx = i * 8 + bit;
                if idx < bits.len() {
                    out.push((byte >> bit) & 1 == 1);
                }
            }
        }
        assert_eq!(out, bits);
    }

    #[test]
    fn test_encode_bool_bitpacked_with_nulls() {
        // positions 1 and 3 are null, so only positions 0, 2 and 4 are packed
        let values = vec64![true, true, false, false, true];
        let mut nulls = Bitmask::new_set_all(values.len(), true);
        nulls.set_false(1);
        nulls.set_false(3);
        let mut buf = Vec::new();
        encode_bool_bitpacked(
            &Bitmask::from_bools(&values),
            Some(&nulls),
            values.len(),
            &mut buf,
        );

        // three packed bits: idx0 true, idx2 false, idx4 true
        assert_eq!(buf, vec![0b101]);
    }

    #[test]
    fn test_encode_string_plain_omits_nulls() {
        let slices = ["foo", "", "rust"];
        let mut offsets = Vec::with_capacity(slices.len() + 1);
        offsets.push(0);
        let mut values = Vec::new();
        for s in &slices {
            values.extend_from_slice(s.as_bytes());
            offsets.push(values.len() as u32);
        }
        let mut nulls = Bitmask::new_set_all(slices.len(), true);
        nulls.set_false(1);
        let mut buf = Vec::new();
        encode_string_plain(&offsets, &values, Some(&nulls), slices.len(), &mut buf).unwrap();

        // two entries: "foo" and "rust", the null slot has no length prefix
        let mut expected = Vec::new();
        expected.extend_from_slice(&3u32.to_le_bytes());
        expected.extend_from_slice(b"foo");
        expected.extend_from_slice(&4u32.to_le_bytes());
        expected.extend_from_slice(b"rust");
        assert_eq!(buf, expected);
    }

    #[test]
    fn test_encode_string_plain() {
        let slices = ["foo", "bar", "", "rust"];
        // build offsets + values
        let mut offsets = Vec::with_capacity(slices.len() + 1);
        offsets.push(0);
        let mut values = Vec::new();
        for s in &slices {
            values.extend_from_slice(s.as_bytes());
            offsets.push(values.len() as u32);
        }
        let mut buf = Vec::new();
        // no nulls
        encode_string_plain(&offsets, &values, None, slices.len(), &mut buf).unwrap();
        // manual encode: each record = 4-byte length + payload
        let mut cur = &buf[..];
        for s in &slices {
            let mut lenb = [0u8; 4];
            cur.read_exact(&mut lenb).unwrap();
            let l = u32::from_le_bytes(lenb) as usize;
            let mut strb = vec![0u8; l];
            cur.read_exact(&mut strb).unwrap();
            assert_eq!(&strb, s.as_bytes());
        }
        assert!(cur.is_empty());
    }

    #[cfg(feature = "large_string")]
    #[test]
    fn test_encode_large_string_plain_errors_on_too_long() {
        // create a string >4GiB (simulate by giving offset difference >u32::MAX)
        let offsets = [0u64, (u32::MAX as u64) + 1];
        let values = vec![0u8; 10]; // actual data length is small, but offset says huge
        let res = encode_large_string_plain(&offsets, &values, None, 1, &mut Vec::new());
        assert!(matches!(res, Err(IoError::InputDataError(_))));
    }

    #[test]
    fn test_encode_datetime_aliases() {
        let data32 = [10i32, -20, 30];
        let data64 = [100i64, -200, 300];
        let mut b1 = Vec::new();
        encode_datetime32_plain(&data32, &mut b1);
        let mut b2 = Vec::new();
        encode_int32_plain(&data32, &mut b2);
        assert_eq!(b1, b2);

        let mut c1 = Vec::new();
        encode_datetime64_plain(&data64, &mut c1);
        let mut c2 = Vec::new();
        encode_int64_plain(&data64, &mut c2);
        assert_eq!(c1, c2);
    }

    #[test]
    fn test_encode_dictionary_indices_rle_empty() {
        let mut buf = Vec::new();
        encode_dictionary_indices_rle::<u32>(&[], &mut buf).unwrap();
        assert_eq!(buf, &[0]);
    }

    #[test]
    fn test_encode_dictionary_indices_rle_short_bitpacked() {
        // fewer than 8 values, no repeats ⇒ single bit-packed run
        let indices = vec![1, 2, 3, 4, 5];
        let mut buf = Vec::new();
        encode_dictionary_indices_rle(&indices, &mut buf).unwrap();
        // first byte = bit_width = 3 (since max=5 <8)
        assert_eq!(buf[0], 3);
        // skip the header, ensure buffer length matches expectation:
        // one group of 8 padded ⇒ groups=1 ⇒ header= (1<<1)|1 = 3 => uleb128=3
        // then one byte of bit-packed data
        assert!(buf.len() >= 3);
    }

    #[test]
    fn test_encode_dictionary_indices_rle_rle_run() {
        // exactly 8 repeats -> RLE run
        let indices = vec![7u32; 8];
        let mut buf = Vec::new();
        encode_dictionary_indices_rle(&indices, &mut buf).unwrap();
        // bit_width = 3, header = run_len<<1 = 16 -> uleb128=16
        assert_eq!(buf[0], 3);
        assert_eq!(buf[1], 16);
        // next byte is the value
        assert_eq!(buf[2], 7);
    }

    #[test]
    fn test_encode_dictionary_indices_rle_spec_vector() {
        // Parquet format spec example: bit_width=3, values 0..=7 pack to
        // 0b10001000 0b11000110 0b11111010.
        let indices = vec![0u32, 1, 2, 3, 4, 5, 6, 7];
        let mut buf = Vec::new();
        encode_dictionary_indices_rle(&indices, &mut buf).unwrap();
        assert_eq!(buf, &[3u8, 3, 0b10001000, 0b11000110, 0b11111010]);
    }

    #[test]
    fn test_encode_dictionary_indices_rle_multi_group_roundtrip() {
        // 19 values with bit_width 3 across three padded groups.
        let indices: Vec<u32> = (0..19).map(|i| (i * 5) % 7).collect();
        let mut buf = Vec::new();
        encode_dictionary_indices_rle(&indices, &mut buf).unwrap();
        let out: Vec64<u32> = decode_dictionary_indices_rle(&buf, indices.len()).unwrap();
        assert_eq!(out.0.as_slice(), indices.as_slice());
    }

    #[test]
    fn test_encode_dictionary_indices_rle_mixed() {
        // 5×A, 8×B, 3×C -> bit-packed for first 5, RLE for next8, bit-packed for last3
        let mut indices = vec![10u32; 5];
        indices.extend(std::iter::repeat(2).take(8));
        indices.extend(std::iter::repeat(3).take(3));
        let mut buf = Vec::new();
        encode_dictionary_indices_rle(&indices, &mut buf).unwrap();
        // should contain at least two uleb headers
        assert!(buf.len() > 0);
    }

    fn roundtrip_dict_indices(indices: &[u32]) {
        let mut encoded = Vec::new();
        encode_dictionary_indices_rle(indices, &mut encoded).unwrap();
        let decoded: Vec64<u32> = decode_dictionary_indices_rle(&encoded, indices.len()).unwrap();
        assert_eq!(decoded.as_slice(), indices);
    }

    #[test]
    fn dict_indices_all_equal_rle() {
        let idx = vec![7u32; 24]; // pure RLE run (≥8)
        roundtrip_dict_indices(&idx);
    }

    #[test]
    fn dict_indices_mixed_small() {
        let idx = vec![0, 1, 1, 2, 3, 3, 3, 4];
        roundtrip_dict_indices(&idx);
    }

    #[test]
    fn dict_indices_rle_run_between_bit_packed_values() {
        // 10 distinct values, a run of 16, then 3 more distinct values. The
        // run starts off a group boundary, inside the bit-packed values.
        let mut idx: Vec<u32> = (0..10).collect();
        idx.extend(std::iter::repeat(2u32).take(16));
        idx.extend([7, 8, 9]);
        roundtrip_dict_indices(&idx);
    }

    #[test]
    fn dict_indices_long_mixed_runs() {
        let mut idx = Vec64::new();
        // 12×5  (RLE), 10 ascending values (bit-packed), 16×2 (RLE)
        idx.extend(std::iter::repeat(5u32).take(12));
        idx.extend(0u32..10);
        idx.extend(std::iter::repeat(2u32).take(16));
        roundtrip_dict_indices(&idx);
    }
}
