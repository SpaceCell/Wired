// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Verifies that synchronous stream, asynchronous stream, file and
//! memory-mapped IPC readers share dictionaries across record batches.

use std::io::Cursor;
use std::sync::Arc;

use futures_util::stream::StreamExt;
use lightstream::enums::{BufferChunkSize, IPCMessageProtocol};
use lightstream::models::readers::ipc::file_table::FileTableReader;
use lightstream::models::readers::ipc::sync_table::SyncTableReader;
use lightstream::models::readers::ipc::table::TableReader;
use lightstream::models::streams::disk::DiskByteStream;
use lightstream::models::writers::ipc::sync_table::SyncTableWriter;
use lightstream::models::writers::ipc::table::TableWriter;
use minarrow::{
    Array, CategoricalArray, Field, FieldArray, Integer, MaskedArray, Table, TextArray, Vec64,
};
use tempfile::tempdir;

/// Dictionary values in index order.
const DICTIONARY_VALUES: [&str; 3] = ["AAPL", "MSFT", "GOOG"];

/// Creates two categorical arrays with different indices and a shared dictionary.
fn categorical_pair<T: Integer>() -> (CategoricalArray<T>, CategoricalArray<T>) {
    let first = CategoricalArray::<T>::from_values(["AAPL", "MSFT", "AAPL", "GOOG"]);
    let codes: Vec64<T> = [2usize, 0, 1].iter().map(|&c| T::from_usize(c)).collect();
    let second = CategoricalArray::new_existing_dict(codes, first.dictionary.clone(), None);
    (first, second)
}

/// Creates two tables with one categorical column per enabled index width.
fn written_tables() -> (Table, Table) {
    let mut first = Vec::new();
    let mut second = Vec::new();

    let (a, b) = categorical_pair::<u32>();
    first.push(FieldArray::from_arr("sym32", Array::TextArray(TextArray::Categorical32(Arc::new(a)))));
    second.push(FieldArray::from_arr("sym32", Array::TextArray(TextArray::Categorical32(Arc::new(b)))));

    #[cfg(feature = "default_categorical_8")]
    {
        let (a, b) = categorical_pair::<u8>();
        first.push(FieldArray::from_arr("sym8", Array::TextArray(TextArray::Categorical8(Arc::new(a)))));
        second.push(FieldArray::from_arr("sym8", Array::TextArray(TextArray::Categorical8(Arc::new(b)))));
    }

    #[cfg(feature = "extended_categorical")]
    {
        let (a, b) = categorical_pair::<u16>();
        first.push(FieldArray::from_arr("sym16", Array::TextArray(TextArray::Categorical16(Arc::new(a)))));
        second.push(FieldArray::from_arr("sym16", Array::TextArray(TextArray::Categorical16(Arc::new(b)))));

        let (a, b) = categorical_pair::<u64>();
        first.push(FieldArray::from_arr("sym64", Array::TextArray(TextArray::Categorical64(Arc::new(a)))));
        second.push(FieldArray::from_arr("sym64", Array::TextArray(TextArray::Categorical64(Arc::new(b)))));
    }

    (Table::new("quotes", Some(first)), Table::new("quotes", Some(second)))
}

fn schema(table: &Table) -> Vec<Field> {
    table.cols.iter().map(|c| (*c.field).clone()).collect()
}

/// Returns the column's decoded strings, using `None` for null entries.
fn column_strings(array: &Array) -> Vec<Option<String>> {
    fn strings<T: Integer>(cat: &CategoricalArray<T>) -> Vec<Option<String>> {
        (0..cat.len()).map(|i| cat.get_str(i).map(str::to_owned)).collect()
    }
    match array {
        Array::TextArray(TextArray::Categorical32(c)) => strings(c),
        #[cfg(feature = "default_categorical_8")]
        Array::TextArray(TextArray::Categorical8(c)) => strings(c),
        #[cfg(feature = "extended_categorical")]
        Array::TextArray(TextArray::Categorical16(c)) => strings(c),
        #[cfg(feature = "extended_categorical")]
        Array::TextArray(TextArray::Categorical64(c)) => strings(c),
        other => panic!("expected a categorical column, got {other:?}"),
    }
}

fn shares_dictionary(a: &Array, b: &Array) -> bool {
    match (a, b) {
        (
            Array::TextArray(TextArray::Categorical32(x)),
            Array::TextArray(TextArray::Categorical32(y)),
        ) => x.dictionary.shares_with(&y.dictionary),
        #[cfg(feature = "default_categorical_8")]
        (
            Array::TextArray(TextArray::Categorical8(x)),
            Array::TextArray(TextArray::Categorical8(y)),
        ) => x.dictionary.shares_with(&y.dictionary),
        #[cfg(feature = "extended_categorical")]
        (
            Array::TextArray(TextArray::Categorical16(x)),
            Array::TextArray(TextArray::Categorical16(y)),
        ) => x.dictionary.shares_with(&y.dictionary),
        #[cfg(feature = "extended_categorical")]
        (
            Array::TextArray(TextArray::Categorical64(x)),
            Array::TextArray(TextArray::Categorical64(y)),
        ) => x.dictionary.shares_with(&y.dictionary),
        other => panic!("expected categorical columns of one width, got {other:?}"),
    }
}

/// Verifies dictionary sharing between batches and compares decoded values with the input.
fn assert_decoded(decoded: &[Table], reader: &str) {
    let (first, second) = written_tables();
    assert_eq!(decoded.len(), 2, "{reader}: table count");
    assert_eq!(decoded[0].cols.len(), first.cols.len(), "{reader}: column count");

    for (col_idx, written) in first.cols.iter().enumerate() {
        let name = &written.field.name;
        let a = &decoded[0].cols[col_idx].array;
        let b = &decoded[1].cols[col_idx].array;
        assert!(
            shares_dictionary(a, b),
            "{reader}: column '{name}' holds separate dictionaries"
        );
        assert_eq!(
            column_strings(a),
            column_strings(&written.array),
            "{reader}: column '{name}' strings in the first table"
        );
        assert_eq!(
            column_strings(b),
            column_strings(&second.cols[col_idx].array),
            "{reader}: column '{name}' strings in the second table"
        );
    }
}

#[test]
fn sync_stream_reader_shares_dictionaries() {
    let (first, second) = written_tables();
    let mut bytes = Vec::new();
    {
        let mut writer = SyncTableWriter::<_, Vec64<u8>>::new(
            &mut bytes,
            schema(&first),
            IPCMessageProtocol::Stream,
            None,
        );
        writer.write_table(first, None).unwrap();
        writer.write_table(second, None).unwrap();
        writer.finish().unwrap();
    }

    let decoded = SyncTableReader::<_, Vec64<u8>>::new(
        Cursor::new(bytes),
        1 << 16,
        IPCMessageProtocol::Stream,
        None,
    )
    .read_all_tables()
    .unwrap();
    assert_decoded(&decoded, "SyncTableReader");
}

#[tokio::test]
async fn async_stream_reader_shares_dictionaries() {
    let (first, second) = written_tables();
    let dir = tempdir().unwrap();
    let path = dir.path().join("shared_dictionary_stream.arrow");
    {
        let file = tokio::fs::File::create(&path).await.unwrap();
        let mut writer =
            TableWriter::new(file, schema(&first), IPCMessageProtocol::Stream, None).unwrap();
        writer.write_all_tables(vec![first, second]).await.unwrap();
    }

    let stream = DiskByteStream::open(&path, BufferChunkSize::Custom(128 * 1024))
        .await
        .unwrap();
    let mut reader =
        TableReader::<Vec64<u8>>::new(stream, 128 * 1024, IPCMessageProtocol::Stream, None);
    let mut decoded = Vec::new();
    while let Some(table) = reader.next().await {
        decoded.push(table.unwrap());
    }
    assert_decoded(&decoded, "TableReader");
}

/// Writes the test tables and returns the temporary directory and file path.
async fn write_file() -> (tempfile::TempDir, std::path::PathBuf) {
    let (first, second) = written_tables();
    let dir = tempdir().unwrap();
    let path = dir.path().join("shared_dictionary_file.arrow");
    let file = tokio::fs::File::create(&path).await.unwrap();
    let mut writer =
        TableWriter::new(file, schema(&first), IPCMessageProtocol::File, None).unwrap();
    // Register the dictionaries before writing the file's record batches.
    for dict_id in 0..first.cols.len() {
        let values = DICTIONARY_VALUES.iter().map(|s| s.to_string()).collect();
        writer.register_dictionary(dict_id as i64, values);
    }
    writer.write_all_tables(vec![first, second]).await.unwrap();
    (dir, path)
}

#[tokio::test]
async fn file_table_reader_shares_dictionaries() {
    let (_dir, path) = write_file().await;
    let reader = FileTableReader::open(&path).unwrap();
    assert_eq!(reader.num_batches(), 2);
    let decoded = vec![reader.read_batch(0).unwrap(), reader.read_batch(1).unwrap()];
    assert_decoded(&decoded, "FileTableReader");
}

#[cfg(feature = "mmap")]
#[tokio::test]
async fn mmap_table_reader_shares_dictionaries() {
    use lightstream::models::readers::ipc::mmap_table::MmapTableReader;

    let (_dir, path) = write_file().await;
    let reader = MmapTableReader::open(&path).unwrap();
    assert_eq!(reader.num_batches(), 2);
    let decoded = vec![reader.read_batch(0).unwrap(), reader.read_batch(1).unwrap()];
    assert_decoded(&decoded, "MmapTableReader");
}
