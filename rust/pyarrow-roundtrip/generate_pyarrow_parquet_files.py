#!/usr/bin/env python3
"""Generate the PyArrow Parquet fixture files for tests/pyarrow_parquet.rs.

Each file exercises one combination of the page layouts pyarrow can write,
so the reader is checked against real parquet-cpp output rather than
lightstream's own encoder:

  - pyarrow_simple.parquet: three required columns written with pyarrow's
    defaults (Snappy, dictionary encoding, DataPageV1)
  - pyarrow_nullable_row_groups.parquet: nullable columns with nulls, split
    across three row groups, written with pyarrow's defaults
  - pyarrow_plain_v2.parquet: the same nullable data with dictionary
    encoding off, DataPageV2 and no compression
  - pyarrow_dictionary_v2.parquet: the same nullable data with dictionary
    encoding on, DataPageV2 and Snappy
  - pyarrow_temporal_decimal.parquet: date, time, timestamp and decimal
    columns with nulls, written with pyarrow's defaults. Nanosecond units
    and decimals exercise the LogicalType annotation
  - pyarrow_all_types.parquet, pyarrow_all_types_no_nulls.parquet and
    pyarrow_all_types_empty.parquet: one column for every Minarrow column
    type, with nulls, without nulls and with no rows, uncompressed.
    tests/parquet_column_types.rs reads them and compares them with its own
    table of the same values, and validate_lightstream_parquet.py compares
    them with the files Lightstream writes from that table

The fixtures are committed alongside this script. Run from rust/ to
regenerate them:

    python3 pyarrow-roundtrip/generate_pyarrow_parquet_files.py
"""

import os
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def simple_table() -> pa.Table:
    """The three-column table from the original defect report."""
    return pa.table(
        {
            "id": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
            "name": pa.array(["Alice", "Bob", "Charlie", "Diana", "Eve"], type=pa.string()),
            "score": pa.array([85.5, 92.0, 78.3, 95.1, 88.7], type=pa.float64()),
        }
    )


def nullable_table() -> pa.Table:
    """Seven rows over the basic types, matching expected_nullable_table in Rust."""
    return pa.table(
        {
            "int32": pa.array([1, None, 3, 4, None, 6, 7], type=pa.int32()),
            "int64": pa.array([100, 101, None, 103, 104, 105, None], type=pa.int64()),
            "float32": pa.array([0.5, 1.5, 2.5, None, 4.5, 5.5, 6.5], type=pa.float32()),
            "float64": pa.array([None, -1.0, -2.0, -3.0, -4.0, None, -6.0], type=pa.float64()),
            "bool": pa.array([True, False, None, True, False, True, None], type=pa.bool_()),
            "string": pa.array(["a", "b", "a", None, "c", "b", "a"], type=pa.string()),
        }
    )


def temporal_decimal_table() -> pa.Table:
    """Five rows of temporal and decimal types, matching the expectations in
    reads_pyarrow_temporal_and_decimal_columns in Rust."""
    return pa.table(
        {
            "date": pa.array([0, 1, None, 19_000, -5], type=pa.date32()),
            "time_ms": pa.array([0, 1_000, None, 43_200_000, 86_399_999], type=pa.time32("ms")),
            "time_us": pa.array([0, None, 2_000_000, 43_200_000_000, 86_399_999_999], type=pa.time64("us")),
            "ts_ms": pa.array([0, 1_700_000_000_000, None, -1, 86_400_000], type=pa.timestamp("ms")),
            "ts_us": pa.array([0, 1_700_000_000_000_000, None, -1, 1], type=pa.timestamp("us")),
            "ts_ns": pa.array([0, 1_700_000_000_000_000_000, None, -1, 1], type=pa.timestamp("ns")),
            "ts_us_utc": pa.array([0, 1_700_000_000_000_000, None, -1, 1], type=pa.timestamp("us", tz="UTC")),
            "dec32": pa.array(
                [Decimal("1.25"), None, Decimal("-3.50"), Decimal("0.01"), Decimal("99999.99")],
                type=pa.decimal32(7, 2),
            ),
            "dec64": pa.array(
                [Decimal("1.2345"), Decimal("-1.0000"), None, Decimal("0.0001"), Decimal("12345678901234.5678")],
                type=pa.decimal64(18, 4),
            ),
            "dec128": pa.array(
                [Decimal("1.000001"), None, Decimal("-1.000001"), Decimal("0.000000"), Decimal("12345678901234567890123456789012.123456")],
                type=pa.decimal128(38, 6),
            ),
        }
    )


ALL_TYPES_ROWS = 10


def all_types_table(n_rows: int, nulls: bool) -> pa.Table:
    """One column for every Minarrow column type, matching all_types_table in
    tests/parquet_column_types.rs. With nulls, every third row from row one
    is null."""

    def values(value, typ):
        return pa.array(
            [None if nulls and i % 3 == 1 else value(i) for i in range(n_rows)],
            type=typ,
        )

    def categorical(index_type):
        indices = values(lambda i: i % 3, index_type)
        return pa.DictionaryArray.from_arrays(indices, pa.array(["red", "green", "blue"]))

    def decimal(unscaled, typ):
        return values(lambda i: Decimal(unscaled(i)).scaleb(-typ.scale), typ)

    return pa.table(
        {
            "null": pa.nulls(n_rows),
            "bool": values(lambda i: i % 2 == 0, pa.bool_()),
            "int8": values(lambda i: i * 3 - 7, pa.int8()),
            "int16": values(lambda i: i * 300 - 1_000, pa.int16()),
            "int32": values(lambda i: i * 100_003 - 7, pa.int32()),
            "int64": values(lambda i: -i * 1_000_000_007, pa.int64()),
            "uint8": values(lambda i: i * 20 + 1, pa.uint8()),
            "uint16": values(lambda i: i * 6_000 + 1, pa.uint16()),
            "uint32": values(lambda i: i * 400_000_001, pa.uint32()),
            "uint64": values(lambda i: (1 << 40) + i, pa.uint64()),
            "float32": values(lambda i: i * 0.5 - 1.0, pa.float32()),
            "float64": values(lambda i: i * 0.25 - 2.0, pa.float64()),
            "string": values(lambda i: f"s{i}", pa.string()),
            "large_string": values(lambda i: f"L{i}", pa.large_string()),
            "cat8": categorical(pa.uint8()),
            "cat16": categorical(pa.uint16()),
            "cat32": categorical(pa.uint32()),
            "cat64": categorical(pa.uint64()),
            "date32": values(lambda i: 19_000 + i, pa.date32()),
            "date64": values(lambda i: (19_000 + i) * 86_400_000, pa.date64()),
            "ts_s": values(lambda i: 1_700_000_000 + i, pa.timestamp("s")),
            "ts_ms": values(lambda i: 1_700_000_000_000 + i * 1_001, pa.timestamp("ms")),
            "ts_us": values(lambda i: 1_700_000_000_000 + i * 1_001, pa.timestamp("us")),
            "ts_ns": values(lambda i: 1_700_000_000_000 + i * 1_001, pa.timestamp("ns")),
            "ts_us_tz": values(
                lambda i: 1_700_000_000_000 + i * 1_001,
                pa.timestamp("us", tz="America/New_York"),
            ),
            "time32_s": values(lambda i: i * 61, pa.time32("s")),
            "time32_ms": values(lambda i: i * 61_001, pa.time32("ms")),
            "time64_us": values(lambda i: i * 61_000_001, pa.time64("us")),
            "time64_ns": values(lambda i: i * 61_000_000_001, pa.time64("ns")),
            "duration_s": values(lambda i: i * 1_000 - 3, pa.duration("s")),
            "duration_ms": values(lambda i: i * 1_000 - 3, pa.duration("ms")),
            "duration_us": values(lambda i: i * 1_000 - 3, pa.duration("us")),
            "duration_ns": values(lambda i: i * 1_000 - 3, pa.duration("ns")),
            "dec32": decimal(lambda i: i * 125 - 500, pa.decimal32(7, 2)),
            "dec64": decimal(lambda i: i * 1_000_003 - 7, pa.decimal64(18, 4)),
            "dec128": decimal(lambda i: (i - 5) * 10**21, pa.decimal128(38, 6)),
            "dec128_p10": decimal(lambda i: i * 99 - 3, pa.decimal128(10, 2)),
        }
    )


def main() -> None:
    simple = simple_table()
    pq.write_table(simple, os.path.join(OUT_DIR, "pyarrow_simple.parquet"))

    nullable = nullable_table()
    pq.write_table(
        nullable,
        os.path.join(OUT_DIR, "pyarrow_nullable_row_groups.parquet"),
        row_group_size=3,
    )
    pq.write_table(
        nullable,
        os.path.join(OUT_DIR, "pyarrow_plain_v2.parquet"),
        use_dictionary=False,
        data_page_version="2.0",
        compression="none",
    )
    pq.write_table(
        nullable,
        os.path.join(OUT_DIR, "pyarrow_dictionary_v2.parquet"),
        data_page_version="2.0",
        compression="snappy",
    )
    pq.write_table(
        temporal_decimal_table(),
        os.path.join(OUT_DIR, "pyarrow_temporal_decimal.parquet"),
    )
    for suffix, n_rows, nulls in (
        ("", ALL_TYPES_ROWS, True),
        ("_no_nulls", ALL_TYPES_ROWS, False),
        ("_empty", 0, True),
    ):
        pq.write_table(
            all_types_table(n_rows, nulls),
            os.path.join(OUT_DIR, f"pyarrow_all_types{suffix}.parquet"),
            compression="none",
        )
    for name in sorted(os.listdir(OUT_DIR)):
        if name.startswith("pyarrow_") and name.endswith(".parquet"):
            print(f"wrote {name}")


if __name__ == "__main__":
    main()
