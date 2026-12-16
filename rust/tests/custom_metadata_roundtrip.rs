// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Verify that Arrow IPC record batch metadata survives a write/read
//! round trip over TCP, WebSocket, Unix domain sockets and an in-memory stream.

#![cfg(all(feature = "table_metadata", any(feature = "tcp", feature = "uds")))]

use std::collections::BTreeMap;

use minarrow::{Field, FieldArray, Table, arr_f64, arr_i64};

fn table(n_rows: i64) -> Table {
    let ids: Vec<i64> = (0..n_rows).collect();
    let values: Vec<f64> = (0..n_rows).map(|i| i as f64 * 0.5).collect();
    Table::new(
        "metrics".to_string(),
        Some(vec![
            FieldArray::from_arr("id", arr_i64!(ids)),
            FieldArray::from_arr("value", arr_f64!(values)),
        ]),
    )
}

fn schema() -> Vec<Field> {
    table(0).cols.iter().map(|col| (*col.field).clone()).collect()
}

fn metadata() -> Vec<(String, String)> {
    vec![
        ("metric_id".to_string(), "trade_vwap".to_string()),
        ("exception_count".to_string(), "3".to_string()),
    ]
}

/// Expected metadata on the decoded table.
fn decoded() -> BTreeMap<String, String> {
    metadata().into_iter().collect()
}

/// Verify that both tables arrive in order and only the first has metadata.
fn assert_read(read: Vec<Table>, transport: &str) {
    assert_eq!(read.len(), 2, "{transport}");
    assert_eq!(read[0].cols, table(3).cols, "{transport}");
    assert_eq!(read[0].metadata(), &decoded(), "{transport}");
    assert_eq!(read[1].cols, table(2).cols, "{transport}");
    assert!(read[1].metadata().is_empty(), "{transport}");
}

#[cfg(feature = "websocket")]
mod websocket {
    use lightstream::models::readers::sync_websocket::SyncWebSocketTableReader;
    use lightstream::models::readers::websocket::WebSocketTableReader;
    use lightstream::models::writers::sync_websocket::SyncWebSocketTableWriter;
    use lightstream::models::writers::websocket::WebSocketTableWriter;
    use lightstream::traits::transport_reader::IPCTransportReader;
    use lightstream::traits::transport_writer::IPCTransportWriter;
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn websocket_metadata_reaches_the_reader() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let writing = tokio::spawn(async move {
            let mut writer = WebSocketTableWriter::connect(&url, schema(), None).await.unwrap();
            writer.write_table(table(3), Some(&metadata())).await.unwrap();
            writer.write_table(table(2), None).await.unwrap();
            writer.finish().await.unwrap();
        });

        let mut reader = WebSocketTableReader::accept(&listener, None).await.unwrap();
        let mut read = Vec::new();
        while let Some(table) = reader.read_next().await.unwrap() {
            read.push(table);
        }
        writing.await.unwrap();
        assert_read(read, "websocket");
    }

    #[test]
    fn sync_websocket_metadata_reaches_the_reader() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let writing = std::thread::spawn(move || {
            let mut writer = SyncWebSocketTableWriter::connect(&url, schema(), None).unwrap();
            writer.write_table(table(3), Some(&metadata())).unwrap();
            writer.write_table(table(2), None).unwrap();
            writer.finish().unwrap();
        });

        let mut reader = SyncWebSocketTableReader::accept(&listener, None).unwrap();
        let mut read = Vec::new();
        while let Some(table) = reader.read_next().unwrap() {
            read.push(table);
        }
        writing.join().unwrap();
        assert_read(read, "sync websocket");
    }
}

#[cfg(feature = "tcp")]
mod tcp {
    use lightstream::models::readers::tcp::TcpTableReader;
    use lightstream::models::writers::tcp::TcpTableWriter;
    use lightstream::traits::transport_reader::IPCTransportReader;
    use lightstream::traits::transport_writer::IPCTransportWriter;
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn tcp_metadata_reaches_the_reader() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let writing = tokio::spawn(async move {
            let mut writer = TcpTableWriter::connect(addr, schema(), None).await.unwrap();
            writer.write_table(table(3), Some(&metadata())).await.unwrap();
            writer.write_table(table(2), None).await.unwrap();
            writer.finish().await.unwrap();
        });

        let mut reader = TcpTableReader::accept(&listener, None).await.unwrap();
        let mut read = Vec::new();
        while let Some(table) = reader.read_next().await.unwrap() {
            read.push(table);
        }
        writing.await.unwrap();
        assert_read(read, "tcp");
    }
}

#[cfg(feature = "uds")]
mod uds {
    use lightstream::models::readers::sync_uds::SyncUdsTableReader;
    use lightstream::models::readers::uds::UdsTableReader;
    use lightstream::models::writers::sync_uds::SyncUdsTableWriter;
    use lightstream::models::writers::uds::UdsTableWriter;
    use lightstream::traits::transport_reader::IPCTransportReader;
    use lightstream::traits::transport_writer::IPCTransportWriter;
    use tokio::net::UnixListener;

    use super::*;

    #[tokio::test]
    async fn uds_metadata_reaches_the_reader() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let writing = tokio::spawn(async move {
            let mut writer = UdsTableWriter::connect(&path, schema(), None).await.unwrap();
            writer.write_table(table(3), Some(&metadata())).await.unwrap();
            writer.write_table(table(2), None).await.unwrap();
            writer.finish().await.unwrap();
        });

        let mut reader = UdsTableReader::accept(&listener, None).await.unwrap();
        let mut read = Vec::new();
        while let Some(table) = reader.read_next().await.unwrap() {
            read.push(table);
        }
        writing.await.unwrap();
        assert_read(read, "uds");
    }

    #[test]
    fn sync_uds_metadata_reaches_the_reader() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.sock");
        let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
        let writing = std::thread::spawn(move || {
            let mut writer = SyncUdsTableWriter::connect(&path, schema(), None).unwrap();
            writer.write_table(table(3), Some(&metadata())).unwrap();
            writer.write_table(table(2), None).unwrap();
            writer.finish().unwrap();
        });

        let mut reader = SyncUdsTableReader::accept(&listener, None).unwrap();
        let mut read = Vec::new();
        while let Some(table) = reader.read_next().unwrap() {
            read.push(table);
        }
        writing.join().unwrap();
        assert_read(read, "sync uds");
    }
}

#[test]
fn ipc_stream_metadata_reaches_the_reader() {
    use lightstream::enums::IPCMessageProtocol;
    use lightstream::models::readers::ipc::sync_table::SyncTableReader;
    use lightstream::models::writers::ipc::sync_table::SyncTableWriter;
    use minarrow::Vec64;

    let mut bytes = Vec::new();
    let mut writer = SyncTableWriter::<_, Vec64<u8>>::new(&mut bytes, schema(), IPCMessageProtocol::Stream, None);
    writer.write_table(table(3), Some(&metadata())).unwrap();
    writer.write_table(table(2), None).unwrap();
    writer.finish().unwrap();
    drop(writer);

    let mut reader =
        SyncTableReader::<_, Vec64<u8>>::new(std::io::Cursor::new(bytes), 64 * 1024, IPCMessageProtocol::Stream, None);
    let mut read = Vec::new();
    while let Some(table) = reader.read_next().unwrap() {
        read.push(table);
    }
    assert_read(read, "ipc stream");
}
