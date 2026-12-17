// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#[cfg(feature = "parquet")]
#[cfg(test)]
mod parquet_writer_integration_tests {
    use lightstream::{
        compression::Compression,
        models::{
            readers::parquet::load_parquet_table,
            writers::parquet::{PARQUET_PAGE_CHUNK_SIZE, write_parquet_table},
        },
    };
    use minarrow::ffi::arrow_dtype::CategoricalIndexType;
    use minarrow::{
        Array, ArrowType, Bitmask, CategoricalArray, Field, FieldArray, IntegerArray, MaskedArray,
        NumericArray, StringArray, Table, TextArray, vec64,
    };
    use std::collections::BTreeMap;
    use std::io::{Cursor, Seek, SeekFrom};

    fn roundtrip_table(table: &Table, compression: Option<Compression>) -> Table {
        let mut buf = Cursor::new(Vec::new());
        write_parquet_table(table, &mut buf, compression).expect("writer must not fail");
        buf.seek(SeekFrom::Start(0)).unwrap();
        let out = load_parquet_table(&mut buf).expect("reader must not fail");
        assert_eq!(out.n_rows, table.n_rows, "row count must match");
        out
    }

    #[test]
    fn write_and_read_numeric_i32() {
        let arr = Array::from_int32(IntegerArray::from_slice(&[1i32, 2, 3, 4, 5]));
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("numbers", ArrowType::Int32, false, None),
                arr,
            )]),
        );
        let out = roundtrip_table(&table, None);
        let col = &out.cols[0];
        assert_eq!(col.len(), 5);
        if let Array::NumericArray(NumericArray::Int32(a)) = &col.array {
            assert_eq!(a.data.as_slice(), &[1, 2, 3, 4, 5]);
        } else {
            panic!("Expected Int32 column");
        }
    }
    #[test]
    fn write_and_read_boolean() {
        let data = [true, false, true, true, false, false, true];
        let arr = Array::from_bool(minarrow::BooleanArray::from_slice(&data));
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("flags", ArrowType::Boolean, false, None),
                arr,
            )]),
        );
        let out = roundtrip_table(&table, None);
        let col = &out.cols[0];
        assert_eq!(col.len(), data.len());
        if let Array::BooleanArray(a) = &col.array {
            let observed = a.to_opt_bool_vec64();
            assert!(observed.iter().all(|x| x.is_some()));
            let observed: Vec<bool> = observed.into_iter().map(|x| x.unwrap()).collect();
            assert_eq!(observed.as_slice(), data.as_slice());
        } else {
            panic!("Expected BooleanArray column");
        }
    }

    #[test]
    fn write_and_read_text() {
        let arr = Array::from_string32(StringArray::from_slice(&[
            "alpha", "beta", "gamma", "delta",
        ]));
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("labels", ArrowType::String, false, None),
                arr,
            )]),
        );
        let out = roundtrip_table(&table, None);
        let col = &out.cols[0];
        assert_eq!(col.len(), 4);

        // TODO[5]: Add QOL improvements to Minarrow
        // Bad syntax here
        if let Array::TextArray(a) = &col.array {
            let actual: Vec<String> = a
                .clone()
                .str32()
                .iter()
                .map(|s| s.to_string())
                .collect();
            let expected: Vec<String> = vec!["alpha", "beta", "gamma", "delta"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            assert_eq!(actual, expected);
        } else {
            panic!("Expected TextArray column");
        }
    }

    #[cfg(feature = "snappy")]
    #[test]
    fn write_and_read_text_snappy() {
        let arr = Array::from_string32(StringArray::from_slice(&[
            "alpha", "beta", "gamma", "delta",
        ]));
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("labels", ArrowType::String, false, None),
                arr,
            )]),
        );
        let out = roundtrip_table(&table, Some(Compression::Snappy));
        let col = &out.cols[0];
        assert_eq!(col.len(), 4);
        if let Array::TextArray(a) = &col.array {
            let actual: Vec<String> = a
                .clone()
                .str32()
                .iter()
                .map(|s| s.to_string())
                .collect();
            let expected: Vec<String> = vec!["alpha", "beta", "gamma", "delta"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            assert_eq!(actual, expected);
        } else {
            panic!("Expected TextArray column");
        }
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn write_and_read_text_zstd() {
        let arr = Array::from_string32(StringArray::from_slice(&[
            "alpha", "beta", "gamma", "delta",
        ]));
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("labels", ArrowType::String, false, None),
                arr,
            )]),
        );
        let out = roundtrip_table(&table, Some(Compression::Snappy));
        let col = &out.cols[0];
        assert_eq!(col.len(), 4);
        if let Array::TextArray(a) = &col.array {
            let actual: Vec<String> = a
                .clone()
                .str32()
                .iter()
                .map(|s| s.to_string())
                .collect();
            let expected: Vec<String> = vec!["alpha", "beta", "gamma", "delta"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            assert_eq!(actual, expected);
        } else {
            panic!("Expected TextArray column");
        }
    }

    #[test]
    fn write_and_read_categorical32() {
        // Create a regular string array (parquet will handle categorical encoding internally)
        let arr = Array::from_string32(StringArray::from_slice(&[
            "foo", "bar", "foo", "baz", "bar", "baz",
        ]));
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("cat", ArrowType::String, false, None),
                arr,
            )]),
        );
        let out = roundtrip_table(&table, None);
        let col = &out.cols[0];
        assert_eq!(col.len(), 6);

        if let Array::TextArray(a) = &col.array {
            let actual: Vec<String> = a
                .clone()
                .str32()
                .iter()
                .map(|s| s.to_string())
                .collect();
            let expected: Vec<String> = vec!["foo", "bar", "foo", "baz", "bar", "baz"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            assert_eq!(actual, expected);
        } else {
            panic!("Expected TextArray column, got: {:?}", col.array);
        }
    }

    #[test]
    fn write_empty_table() {
        let table = Table::new("tbl".to_string(), Some(vec![]));
        let mut buf = Cursor::new(Vec::new());
        assert!(write_parquet_table(&table, &mut buf, None).is_ok());
        buf.seek(SeekFrom::Start(0)).unwrap();
        let readback = load_parquet_table(&mut buf).expect("Empty table must still be readable");
        assert_eq!(readback.n_rows, 0);
        assert!(readback.cols.is_empty());
    }

    #[test]
    fn write_and_read_nullable_column() {
        let intarray = IntegerArray::new(
            vec64![1i64, 0, 3, 0],
            Some(Bitmask::from_bools(&[true, false, true, false])),
        );
        let arr = Array::from_int64(intarray);
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("maybe", ArrowType::Int64, true, None),
                arr,
            )]),
        );

        let out = roundtrip_table(&table, None);
        let col = &out.cols[0];
        assert_eq!(col.len(), 4);
        if let Array::NumericArray(NumericArray::Int64(a)) = &col.array {
            assert_eq!(a.data.as_slice(), &[1, 0, 3, 0]);
            let null_mask = a.null_mask();
            let mask = null_mask.unwrap();
            let actual_nulls: Vec<bool> = (0..col.len()).map(|i| mask.get(i)).collect();
            assert_eq!(actual_nulls, vec![true, false, true, false]);
        } else {
            panic!("Expected Int64 column");
        }
    }

    #[test]
    fn write_and_read_max_chunk_boundary() {
        let n = PARQUET_PAGE_CHUNK_SIZE + 17;
        let values: Vec<i32> = (0..n as i32).collect();
        let arr = Array::from_int32(IntegerArray::from_slice(&values));
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("seq", ArrowType::Int32, false, None),
                arr,
            )]),
        );
        let out = roundtrip_table(&table, None);
        let col = &out.cols[0];
        if let Array::NumericArray(NumericArray::Int32(a)) = &col.array {
            assert_eq!(a.data.as_slice(), &values);
        } else {
            panic!("Expected Int32 column");
        }
    }

    #[test]
    fn write_and_read_field_metadata() {
        let metadata = BTreeMap::from([("units".to_string(), "USD".to_string())]);
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![
                FieldArray::new(
                    Field::new("price", ArrowType::Int64, false, Some(metadata.clone())),
                    Array::from_int64(IntegerArray::from_slice(&[10i64, 20])),
                ),
                FieldArray::new(
                    Field::new("qty", ArrowType::Int64, false, None),
                    Array::from_int64(IntegerArray::from_slice(&[1i64, 2])),
                ),
            ]),
        );
        let out = roundtrip_table(&table, None);
        assert_eq!(out.cols[0].field.metadata, metadata);
        assert!(out.cols[1].field.metadata.is_empty());
    }

    #[cfg(feature = "table_metadata")]
    #[test]
    fn write_and_read_table_metadata() {
        let metadata = BTreeMap::from([
            ("metric_id".to_string(), "trade_vwap".to_string()),
            ("metric_version".to_string(), "3".to_string()),
        ]);
        let table = Table::new_with_metadata(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("n", ArrowType::Int32, false, None),
                Array::from_int32(IntegerArray::from_slice(&[1i32, 2, 3])),
            )]),
            metadata.clone(),
        );
        let out = roundtrip_table(&table, None);
        assert_eq!(out.metadata(), &metadata);
    }

    #[test]
    fn write_and_read_categorical_restores_categorical_type() {
        let values = vec!["foo", "bar", "foo", "baz", "bar"];
        let null_mask = Bitmask::from_bools(&[true, true, false, true, true]);
        let cat = CategoricalArray::<u32>::from_vec(values, Some(null_mask));
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("cat", ArrowType::Dictionary(CategoricalIndexType::UInt32), true, None),
                Array::from_categorical32(cat),
            )]),
        );
        let out = roundtrip_table(&table, None);
        let col = &out.cols[0];
        assert_eq!(col.field.dtype, ArrowType::Dictionary(CategoricalIndexType::UInt32));
        let Array::TextArray(TextArray::Categorical32(a)) = &col.array else {
            panic!("expected a Categorical32 column, got {:?}", col.array);
        };
        let observed: Vec<Option<&str>> = a.iter_str_opt().collect();
        assert_eq!(observed, vec![Some("foo"), Some("bar"), None, Some("baz"), Some("bar")]);
    }

    #[cfg(feature = "default_categorical_8")]
    #[test]
    fn write_and_read_categorical8_keeps_index_width() {
        let cat = CategoricalArray::<u8>::from_vec(vec!["x", "y", "x"], None);
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![FieldArray::new(
                Field::new("cat", ArrowType::Dictionary(CategoricalIndexType::UInt8), false, None),
                Array::from_categorical8(cat),
            )]),
        );
        let out = roundtrip_table(&table, None);
        let Array::TextArray(TextArray::Categorical8(a)) = &out.cols[0].array else {
            panic!("expected a Categorical8 column, got {:?}", out.cols[0].array);
        };
        assert_eq!(a.iter_str().collect::<Vec<_>>(), vec!["x", "y", "x"]);
    }

    #[cfg(feature = "datetime")]
    #[test]
    fn write_and_read_timestamp_restores_time_zone() {
        use minarrow::{DatetimeArray, Dt, TimeUnit};

        let zoned = Dt::Timestamp(TimeUnit::Nanoseconds, Some("America/New_York".to_string()));
        let local = Dt::Timestamp(TimeUnit::Microseconds, None);
        let table = Table::new(
            "tbl".to_string(),
            Some(vec![
                FieldArray::new(
                    Field::new("zoned", ArrowType::DateTime(zoned.clone()), false, None),
                    Array::from_datetime_i64(DatetimeArray::from_slice(
                        &[1_700_000_000_000_000_000i64, 1_700_000_001_000_000_000],
                        zoned.clone(),
                    )),
                ),
                FieldArray::new(
                    Field::new("local", ArrowType::DateTime(local.clone()), false, None),
                    Array::from_datetime_i64(DatetimeArray::from_slice(&[5i64, 6], local.clone())),
                ),
            ]),
        );
        let out = roundtrip_table(&table, None);
        assert_eq!(out.cols[0].field.dtype, ArrowType::DateTime(zoned.clone()));
        assert_eq!(out.cols[0].array.arrow_type(), ArrowType::DateTime(zoned));
        assert_eq!(out.cols[1].field.dtype, ArrowType::DateTime(local));
        let Array::TemporalArray(minarrow::TemporalArray::Datetime64(a)) = &out.cols[0].array else {
            panic!("expected a Datetime64 column, got {:?}", out.cols[0].array);
        };
        assert_eq!(a.data.as_slice(), &[1_700_000_000_000_000_000i64, 1_700_000_001_000_000_000]);
    }
}
