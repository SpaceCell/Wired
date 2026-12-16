#!/usr/bin/env python3
"""Validate Lightstream-written Parquet files with pyarrow.

tests/parquet_column_types.rs writes lightstream_all_types*.parquet from the
values that generate_pyarrow_parquet_files.py writes to the
pyarrow_all_types*.parquet fixtures, with nulls, without nulls and with no
rows. This script reads each pair with pyarrow and checks that every column
of the Lightstream file has the Arrow type and the values of the matching
pyarrow column.

Columns of Lightstream features that were disabled in the Rust test build are
absent from its files and are reported as skipped.

Run the Rust test first, then this script from rust/:

    cargo test --test parquet_column_types --features parquet,datetime,decimal,extended_numeric_types,extended_categorical,large_string
    python3 pyarrow-roundtrip/validate_lightstream_parquet.py

Exits nonzero on any mismatch.
"""

import os
import sys

import pyarrow.parquet as pq

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SUFFIXES = ("", "_no_nulls", "_empty")


def validate(suffix: str) -> bool:
    lightstream_path = os.path.join(OUT_DIR, f"lightstream_all_types{suffix}.parquet")
    pyarrow_path = os.path.join(OUT_DIR, f"pyarrow_all_types{suffix}.parquet")
    label = os.path.basename(lightstream_path)
    if not os.path.exists(lightstream_path):
        print(f"{label}: missing - run `cargo test --test parquet_column_types` first")
        return False

    actual = pq.read_table(lightstream_path)
    expected = pq.read_table(pyarrow_path)

    ok = True
    if actual.num_rows != expected.num_rows:
        print(f"{label}: expected {expected.num_rows} rows, got {actual.num_rows}")
        ok = False

    checked = 0
    skipped = []
    for name in expected.column_names:
        if name not in actual.column_names:
            skipped.append(name)
            continue
        expected_type = expected.schema.field(name).type
        actual_type = actual.schema.field(name).type
        if actual_type != expected_type:
            print(f"{label}: column {name} type {actual_type} != {expected_type}")
            ok = False
            continue
        actual_values = actual.column(name).to_pylist()
        expected_values = expected.column(name).to_pylist()
        if actual_values != expected_values:
            print(f"{label}: column {name} values {actual_values} != {expected_values}")
            ok = False
            continue
        checked += 1

    extra = [name for name in actual.column_names if name not in expected.column_names]
    if extra:
        print(f"{label}: unexpected columns {extra}")
        ok = False

    status = "ok" if ok else "FAILED"
    print(f"{label}: {status}, {checked} columns match", end="")
    print(f", skipped {skipped}" if skipped else "")
    return ok


def main() -> None:
    ok = True
    for suffix in SUFFIXES:
        ok &= validate(suffix)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
