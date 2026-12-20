// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Parquet round-trip and PyArrow interoperability tests.
//!
//! The tests check Arrow types and values for every enabled column type.
//! The Rust tables and PyArrow fixtures use the same three datasets.
//!
//! To generate Lightstream files and compare them with the PyArrow fixtures,
//! run the following from `rust/`.
//!
//! ```text
//! cargo test --test parquet_column_types --features parquet,datetime,decimal,extended_numeric_types,extended_categorical,large_string
//! python3 pyarrow-roundtrip/validate_lightstream_parquet.py
//! ```

#[cfg(feature = "parquet")]
mod parquet_column_types_tests {
    use std::fs::File;
    #[cfg(all(feature = "datetime", feature = "decimal", feature = "extended_numeric_types", feature = "extended_categorical"))]
    use std::io::BufReader;
    use std::io::{Cursor, Seek, SeekFrom};

    use lightstream::models::readers::parquet::load_parquet_table;
    #[cfg(all(feature = "datetime", feature = "decimal", feature = "extended_numeric_types", feature = "extended_categorical"))]
    use lightstream::models::readers::parquet::load_parquet_table_cols;
    use lightstream::models::writers::parquet::write_parquet_table;
    use minarrow::ffi::arrow_dtype::CategoricalIndexType;
    #[cfg(feature = "datetime")]
    use minarrow::{DatetimeArray, Dt, TimeUnit};
    #[cfg(feature = "decimal")]
    use minarrow::DecimalArray;
    use minarrow::{
        Array, ArrowType, Bitmask, BooleanArray, CategoricalArray, Field, FieldArray, FloatArray,
        IntegerArray, StringArray, Table, Vec64,
    };

    /// Rows in the tables with data.
    const N_ROWS: usize = 10;

    /// Nulls occur at zero-based row indices 1, 4, 7, and so on.
    fn is_valid(i: usize) -> bool {
        i % 3 != 1
    }

    fn mask(n_rows: usize, nulls: bool) -> Option<Bitmask> {
        nulls.then(|| Bitmask::from_bools(&(0..n_rows).map(is_valid).collect::<Vec<_>>()))
    }

    fn values<T>(n_rows: usize, value: impl Fn(usize) -> T) -> Vec64<T> {
        (0..n_rows).map(value).collect()
    }

    fn column(name: &str, dtype: ArrowType, array: Array) -> FieldArray {
        FieldArray::new(Field::new(name, dtype, true, None), array)
    }

    fn strings(n_rows: usize, value: impl Fn(usize) -> String) -> Vec<String> {
        (0..n_rows).map(value).collect()
    }

    /// Categorical values `["red", "green", "blue"][i % 3]`, built from their
    /// dictionary indices.
    fn categories<T: Copy>(n_rows: usize, index: impl Fn(usize) -> T) -> (Vec64<T>, Vec64<String>) {
        (
            values(n_rows, index),
            Vec64::from(vec!["red".to_string(), "green".to_string(), "blue".to_string()]),
        )
    }

    #[cfg(feature = "datetime")]
    fn temporal32(name: &str, dt: Dt, data: Vec64<i32>, mask: Option<Bitmask>) -> FieldArray {
        column(
            name,
            ArrowType::DateTime(dt.clone()),
            Array::from_datetime_i32(DatetimeArray::from_vec64(data, mask, dt)),
        )
    }

    #[cfg(feature = "datetime")]
    fn temporal64(name: &str, dt: Dt, data: Vec64<i64>, mask: Option<Bitmask>) -> FieldArray {
        column(
            name,
            ArrowType::DateTime(dt.clone()),
            Array::from_datetime_i64(DatetimeArray::from_vec64(data, mask, dt)),
        )
    }

    /// Uses the column order and values in the PyArrow fixture generator.
    fn all_types_table(n_rows: usize, nulls: bool) -> Table {
        let n = n_rows;
        let m = || mask(n, nulls);

        let mut cols = vec![
            column("null", ArrowType::Null, Array::Null),
            column(
                "bool",
                ArrowType::Boolean,
                Array::from_bool(BooleanArray::new(
                    Bitmask::from_bools(&(0..n).map(|i| i % 2 == 0).collect::<Vec<_>>()),
                    m(),
                )),
            ),
        ];
        #[cfg(feature = "extended_numeric_types")]
        cols.extend([
            column(
                "int8",
                ArrowType::Int8,
                Array::from_int8(IntegerArray::from_vec64(values(n, |i| i as i8 * 3 - 7), m())),
            ),
            column(
                "int16",
                ArrowType::Int16,
                Array::from_int16(IntegerArray::from_vec64(
                    values(n, |i| i as i16 * 300 - 1_000),
                    m(),
                )),
            ),
        ]);
        cols.extend([
            column(
                "int32",
                ArrowType::Int32,
                Array::from_int32(IntegerArray::from_vec64(
                    values(n, |i| i as i32 * 100_003 - 7),
                    m(),
                )),
            ),
            column(
                "int64",
                ArrowType::Int64,
                Array::from_int64(IntegerArray::from_vec64(
                    values(n, |i| -(i as i64) * 1_000_000_007),
                    m(),
                )),
            ),
        ]);
        #[cfg(feature = "extended_numeric_types")]
        cols.extend([
            column(
                "uint8",
                ArrowType::UInt8,
                Array::from_uint8(IntegerArray::from_vec64(values(n, |i| i as u8 * 20 + 1), m())),
            ),
            column(
                "uint16",
                ArrowType::UInt16,
                Array::from_uint16(IntegerArray::from_vec64(
                    values(n, |i| i as u16 * 6_000 + 1),
                    m(),
                )),
            ),
        ]);
        cols.extend([
            column(
                "uint32",
                ArrowType::UInt32,
                Array::from_uint32(IntegerArray::from_vec64(
                    values(n, |i| i as u32 * 400_000_001),
                    m(),
                )),
            ),
            column(
                "uint64",
                ArrowType::UInt64,
                Array::from_uint64(IntegerArray::from_vec64(
                    values(n, |i| (1u64 << 40) + i as u64),
                    m(),
                )),
            ),
            column(
                "float32",
                ArrowType::Float32,
                Array::from_float32(FloatArray::from_vec64(
                    values(n, |i| i as f32 * 0.5 - 1.0),
                    m(),
                )),
            ),
            column(
                "float64",
                ArrowType::Float64,
                Array::from_float64(FloatArray::from_vec64(
                    values(n, |i| i as f64 * 0.25 - 2.0),
                    m(),
                )),
            ),
            column(
                "string",
                ArrowType::String,
                Array::from_string32(StringArray::from_vec(
                    strings(n, |i| format!("s{i}")).iter().map(String::as_str).collect(),
                    m(),
                )),
            ),
        ]);
        #[cfg(feature = "large_string")]
        cols.push(column(
            "large_string",
            ArrowType::LargeString,
            Array::from_string64(StringArray::from_vec(
                strings(n, |i| format!("L{i}")).iter().map(String::as_str).collect(),
                m(),
            )),
        ));
        #[cfg(feature = "default_categorical_8")]
        {
            let (idx, dict) = categories(n, |i| (i % 3) as u8);
            cols.push(column(
                "cat8",
                ArrowType::Dictionary(CategoricalIndexType::UInt8),
                Array::from_categorical8(CategoricalArray::new(idx, dict, m())),
            ));
        }
        #[cfg(feature = "extended_categorical")]
        {
            let (idx, dict) = categories(n, |i| (i % 3) as u16);
            cols.push(column(
                "cat16",
                ArrowType::Dictionary(CategoricalIndexType::UInt16),
                Array::from_categorical16(CategoricalArray::new(idx, dict, m())),
            ));
        }
        {
            let (idx, dict) = categories(n, |i| (i % 3) as u32);
            cols.push(column(
                "cat32",
                ArrowType::Dictionary(CategoricalIndexType::UInt32),
                Array::from_categorical32(CategoricalArray::new(idx, dict, m())),
            ));
        }
        #[cfg(feature = "extended_categorical")]
        {
            let (idx, dict) = categories(n, |i| (i % 3) as u64);
            cols.push(column(
                "cat64",
                ArrowType::Dictionary(CategoricalIndexType::UInt64),
                Array::from_categorical64(CategoricalArray::new(idx, dict, m())),
            ));
        }
        #[cfg(feature = "datetime")]
        {
            let ts = |i: usize| 1_700_000_000_000 + i as i64 * 1_001;
            let duration = |i: usize| i as i64 * 1_000 - 3;
            cols.extend([
                temporal32("date32", Dt::Date32, values(n, |i| 19_000 + i as i32), m()),
                temporal64(
                    "date64",
                    Dt::Date64,
                    values(n, |i| (19_000 + i as i64) * 86_400_000),
                    m(),
                ),
                temporal64(
                    "ts_s",
                    Dt::Timestamp(TimeUnit::Seconds, None),
                    values(n, |i| 1_700_000_000 + i as i64),
                    m(),
                ),
                temporal64("ts_ms", Dt::Timestamp(TimeUnit::Milliseconds, None), values(n, ts), m()),
                temporal64("ts_us", Dt::Timestamp(TimeUnit::Microseconds, None), values(n, ts), m()),
                temporal64("ts_ns", Dt::Timestamp(TimeUnit::Nanoseconds, None), values(n, ts), m()),
                temporal64(
                    "ts_us_tz",
                    Dt::Timestamp(TimeUnit::Microseconds, Some("America/New_York".to_string())),
                    values(n, ts),
                    m(),
                ),
                temporal32("time32_s", Dt::Time32(TimeUnit::Seconds), values(n, |i| i as i32 * 61), m()),
                temporal32(
                    "time32_ms",
                    Dt::Time32(TimeUnit::Milliseconds),
                    values(n, |i| i as i32 * 61_001),
                    m(),
                ),
                temporal64(
                    "time64_us",
                    Dt::Time64(TimeUnit::Microseconds),
                    values(n, |i| i as i64 * 61_000_001),
                    m(),
                ),
                temporal64(
                    "time64_ns",
                    Dt::Time64(TimeUnit::Nanoseconds),
                    values(n, |i| i as i64 * 61_000_000_001),
                    m(),
                ),
                temporal64("duration_s", Dt::Duration64(TimeUnit::Seconds), values(n, duration), m()),
                temporal64(
                    "duration_ms",
                    Dt::Duration64(TimeUnit::Milliseconds),
                    values(n, duration),
                    m(),
                ),
                temporal64(
                    "duration_us",
                    Dt::Duration64(TimeUnit::Microseconds),
                    values(n, duration),
                    m(),
                ),
                temporal64(
                    "duration_ns",
                    Dt::Duration64(TimeUnit::Nanoseconds),
                    values(n, duration),
                    m(),
                ),
            ]);
        }
        #[cfg(feature = "decimal")]
        cols.extend([
            column(
                "dec32",
                ArrowType::Decimal32(7, 2),
                Array::from_decimal32(DecimalArray::from_vec64(
                    values(n, |i| i as i32 * 125 - 500),
                    m(),
                    7,
                    2,
                )),
            ),
            column(
                "dec64",
                ArrowType::Decimal64(18, 4),
                Array::from_decimal64(DecimalArray::from_vec64(
                    values(n, |i| i as i64 * 1_000_003 - 7),
                    m(),
                    18,
                    4,
                )),
            ),
            column(
                "dec128",
                ArrowType::Decimal128(38, 6),
                Array::from_decimal128(DecimalArray::from_vec64(
                    values(n, |i| (i as i128 - 5) * 1_000_000_000_000_000_000_000),
                    m(),
                    38,
                    6,
                )),
            ),
            column(
                "dec128_p10",
                ArrowType::Decimal128(10, 2),
                Array::from_decimal128(DecimalArray::from_vec64(
                    values(n, |i| i as i128 * 99 - 3),
                    m(),
                    10,
                    2,
                )),
            ),
        ]);

        Table {
            cols,
            n_rows,
            name: "all_types".into(),
            ..Default::default()
        }
    }

    fn column_names(table: &Table) -> Vec<&str> {
        table.cols.iter().map(|c| c.field.name.as_str()).collect()
    }

    /// Checks column names, types, values, and null-count consistency.
    /// Comparing displayed values makes the check independent of dictionary order.
    fn assert_same_columns(expected: &Table, actual: &Table) {
        assert_eq!(actual.n_rows, expected.n_rows, "row count");
        assert_eq!(column_names(actual), column_names(expected));
        for (e, a) in expected.cols.iter().zip(&actual.cols) {
            let name = &e.field.name;
            assert_eq!(a.field.dtype, e.field.dtype, "{name} field type");
            assert_eq!(a.array.arrow_type(), e.field.dtype, "{name} array type");
            assert_eq!(a.null_count, a.array.null_count(), "{name} null count");
            if e.field.dtype == ArrowType::Null {
                assert!(matches!(a.array, Array::Null), "{name}: {:?}", a.array);
                continue;
            }
            assert_eq!(a.array.len(), expected.n_rows, "{name} length");
            let printed = |array: &Array| {
                (0..expected.n_rows)
                    .map(|i| array.value_to_string(i))
                    .collect::<Vec<_>>()
            };
            assert_eq!(printed(&a.array), printed(&e.array), "{name} values");
        }
    }

    fn roundtrip(table: &Table) -> Table {
        let mut buf = Cursor::new(Vec::new());
        write_parquet_table(table, &mut buf, None).expect("write");
        buf.seek(SeekFrom::Start(0)).unwrap();
        load_parquet_table(&mut buf).expect("read")
    }

    /// Read a pyarrow fixture, keeping the columns of the enabled features.
    #[cfg(all(feature = "datetime", feature = "decimal", feature = "extended_numeric_types", feature = "extended_categorical"))]
    fn read_pyarrow_fixture(name: &str, expected: &Table) -> Table {
        let path = format!("{}/pyarrow-roundtrip/{name}", env!("CARGO_MANIFEST_DIR"));
        let file = File::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}"));
        load_parquet_table_cols(BufReader::new(file), &column_names(expected)).expect("read")
    }

    #[test]
    fn every_type_round_trips_without_nulls() {
        let table = all_types_table(N_ROWS, false);
        assert_same_columns(&table, &roundtrip(&table));
    }

    #[test]
    fn every_type_round_trips_with_nulls() {
        let table = all_types_table(N_ROWS, true);
        let out = roundtrip(&table);
        assert_same_columns(&table, &out);
        let expected_nulls = (0..N_ROWS).filter(|&i| !is_valid(i)).count();
        for c in out.cols.iter().filter(|c| c.field.dtype != ArrowType::Null) {
            assert_eq!(c.null_count, expected_nulls, "{}", c.field.name);
        }
    }

    #[test]
    fn every_type_round_trips_as_an_empty_table() {
        let table = all_types_table(0, true);
        assert_same_columns(&table, &roundtrip(&table));
    }

    /// Verifies that a Null column uses the table's row count and decodes
    /// as nullable even when the input field is marked required.
    #[test]
    fn null_column_round_trips() {
        let table = Table {
            cols: vec![FieldArray::new(
                Field::new("anchor", ArrowType::Null, false, None),
                Array::Null,
            )],
            n_rows: 5,
            name: "nulls".into(),
            ..Default::default()
        };
        let out = roundtrip(&table);
        assert_eq!(out.n_rows, 5);
        assert_eq!(out.cols.len(), 1);
        assert_eq!(out.cols[0].field.name, "anchor");
        assert_eq!(out.cols[0].field.dtype, ArrowType::Null);
        assert!(out.cols[0].field.nullable);
        assert!(matches!(out.cols[0].array, Array::Null));
    }

    /// A Null column between data columns leaves the other columns intact.
    #[test]
    fn null_column_beside_data_columns_round_trips() {
        let table = Table {
            cols: vec![
                column(
                    "before",
                    ArrowType::Int64,
                    Array::from_int64(IntegerArray::from_vec64(values(4, |i| i as i64), None)),
                ),
                column("anchor", ArrowType::Null, Array::Null),
                column(
                    "after",
                    ArrowType::String,
                    Array::from_string32(StringArray::from_vec(vec!["a", "b", "c", "d"], None)),
                ),
            ],
            n_rows: 4,
            name: "mixed".into(),
            ..Default::default()
        };
        assert_same_columns(&table, &roundtrip(&table));
    }

    /// Categorical columns of every index width read back with their index
    /// width, values and nulls.
    #[test]
    fn categorical_columns_round_trip() {
        let n = 300;
        let value = |i: usize| format!("c{}", i % 7);
        let mask = Bitmask::from_bools(&(0..n).map(|i| i % 5 != 0).collect::<Vec<_>>());
        let texts = strings(n, value);
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();

        let mut cols = Vec::new();
        cols.push(column(
            "cat32",
            ArrowType::Dictionary(CategoricalIndexType::UInt32),
            Array::from_categorical32(CategoricalArray::<u32>::from_vec(
                texts.clone(),
                Some(mask.clone()),
            )),
        ));
        #[cfg(feature = "default_categorical_8")]
        cols.push(column(
            "cat8",
            ArrowType::Dictionary(CategoricalIndexType::UInt8),
            Array::from_categorical8(CategoricalArray::<u8>::from_vec(
                texts.clone(),
                Some(mask.clone()),
            )),
        ));
        #[cfg(feature = "extended_categorical")]
        cols.extend([
            column(
                "cat16",
                ArrowType::Dictionary(CategoricalIndexType::UInt16),
                Array::from_categorical16(CategoricalArray::<u16>::from_vec(
                    texts.clone(),
                    Some(mask.clone()),
                )),
            ),
            column(
                "cat64",
                ArrowType::Dictionary(CategoricalIndexType::UInt64),
                Array::from_categorical64(CategoricalArray::<u64>::from_vec(
                    texts.clone(),
                    Some(mask.clone()),
                )),
            ),
        ]);
        let table = Table {
            cols,
            n_rows: n,
            name: "categories".into(),
            ..Default::default()
        };

        let out = roundtrip(&table);
        assert_same_columns(&table, &out);
        for c in &out.cols {
            assert_eq!(c.null_count, n / 5, "{}", c.field.name);
        }
    }

    // The PyArrow fixtures hold a column of every type, and their Arrow
    // schema decodes only in builds with every type enabled. Other builds read
    // the Parquet schema, which does not distinguish large strings.
    #[test]
    #[cfg(all(feature = "datetime", feature = "decimal", feature = "extended_numeric_types", feature = "extended_categorical"))]
    fn reads_pyarrow_columns_of_every_type_with_nulls() {
        let expected = all_types_table(N_ROWS, true);
        assert_same_columns(&expected, &read_pyarrow_fixture("pyarrow_all_types.parquet", &expected));
    }

    #[test]
    #[cfg(all(feature = "datetime", feature = "decimal", feature = "extended_numeric_types", feature = "extended_categorical"))]
    fn reads_pyarrow_columns_of_every_type_without_nulls() {
        let expected = all_types_table(N_ROWS, false);
        assert_same_columns(
            &expected,
            &read_pyarrow_fixture("pyarrow_all_types_no_nulls.parquet", &expected),
        );
    }

    #[test]
    #[cfg(all(feature = "datetime", feature = "decimal", feature = "extended_numeric_types", feature = "extended_categorical"))]
    fn reads_pyarrow_columns_of_every_type_with_no_rows() {
        let expected = all_types_table(0, true);
        assert_same_columns(
            &expected,
            &read_pyarrow_fixture("pyarrow_all_types_empty.parquet", &expected),
        );
    }

    /// Writes the fixtures used by `validate_lightstream_parquet.py`.
    #[test]
    fn writes_lightstream_files_for_pyarrow() {
        for (suffix, n_rows, nulls) in [("", N_ROWS, true), ("_no_nulls", N_ROWS, false), ("_empty", 0, true)] {
            let path = format!(
                "{}/pyarrow-roundtrip/lightstream_all_types{suffix}.parquet",
                env!("CARGO_MANIFEST_DIR")
            );
            let file = File::create(&path).unwrap_or_else(|e| panic!("create {path}: {e}"));
            write_parquet_table(&all_types_table(n_rows, nulls), file, None).expect("write");
        }
    }
}
