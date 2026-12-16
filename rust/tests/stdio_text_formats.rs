// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Stdio CSV and NDJSON integration test.
//!
//! The test runs without libtest to keep harness output out of stdout.
//! It launches itself as a subprocess for each case and checks the piped
//! input or output.

#![cfg(all(feature = "stdio", feature = "csv", feature = "json"))]

use std::env;
use std::io::{self, BufRead, BufReader, Write};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use futures_util::StreamExt;
use lightstream::enums::Format;
use lightstream::models::decoders::csv::CsvDecodeOptions;
use lightstream::models::decoders::json::JsonDecodeOptions;
use lightstream::models::encoders::csv::CsvEncodeOptions;
use lightstream::models::encoders::json::JsonEncodeOptions;
use lightstream::models::readers::stdio::StdinTableReader;
use lightstream::models::writers::csv::CsvWriter;
use lightstream::models::writers::stdio::StdoutTableWriter;
use lightstream::traits::transport_reader::IPCTransportReader;
use lightstream::traits::transport_writer::IPCTransportWriter;
use minarrow::{Field, FieldArray, IntegerArray, StringArray, Table};

const ROLE: &str = "LS_STDIO_ROLE";

const BATCH_ROWS: usize = 2;

const CSV_TEXT: &str = "id,name\n1,a\n2,b\n3,c\n";
const NDJSON_TEXT: &str = "{\"id\":1,\"name\":\"a\"}\n{\"id\":2,\"name\":\"b\"}\n{\"id\":3,\"name\":\"c\"}\n";

fn table(ids: &[i64], names: &[&str]) -> Table {
    let ids = FieldArray::from_arr("id", IntegerArray::<i64>::from_slice(ids));
    let names = FieldArray::from_arr("name", StringArray::<u32>::from_slice(names));
    Table::new("t", Some(vec![ids, names]))
}

fn schema(table: &Table) -> Vec<Field> {
    table.cols.iter().map(|c| c.field.as_ref().clone()).collect()
}

fn written_tables() -> Vec<Table> {
    vec![table(&[1, 2], &["a", "b"]), table(&[3], &["c"])]
}

fn csv_of(tables: &[Table]) -> String {
    let mut writer = CsvWriter::new_vec();
    for t in tables {
        writer.write_table(t).unwrap();
    }
    String::from_utf8(writer.into_inner()).unwrap()
}

async fn child(role: &str) -> io::Result<()> {
    match role {
        "read-csv" => {
            let reader = StdinTableReader::for_format(Format::Csv, None)?;
            let tables = reader.read_all_tables().await?;
            assert_eq!(tables.iter().map(|t| t.n_rows).sum::<usize>(), 3);
            assert_eq!(csv_of(&tables[..1]).lines().next(), Some("id,name"));
        }
        "read-csv-batched" => {
            let mut reader = StdinTableReader::csv(CsvDecodeOptions::default(), BATCH_ROWS);
            let mut rows = Vec::new();
            while let Some(t) = reader.next().await {
                rows.push(t?.n_rows);
            }
            assert_eq!(rows, vec![2, 1]);
            let schema = reader.schema().expect("the schema of the first table");
            assert_eq!(schema[0].name, "id");
        }
        "read-ndjson" => {
            let template = written_tables().remove(0);
            let options = JsonDecodeOptions {
                schema: Some(schema(&template)),
                ..JsonDecodeOptions::default()
            };
            let mut reader = StdinTableReader::ndjson(options, BATCH_ROWS);
            let mut tables = Vec::new();
            while let Some(t) = reader.next().await {
                tables.push(t?);
            }
            assert_eq!(tables.iter().map(|t| t.n_rows).collect::<Vec<_>>(), vec![2, 1]);
            // Each table is encoded with its own header row.
            assert_eq!(csv_of(&tables), "id,name\n1,a\n2,b\nid,name\n3,c\n");
        }
        "read-csv-malformed" | "read-ndjson-malformed" => {
            let mut reader = if role == "read-csv-malformed" {
                let options = CsvDecodeOptions {
                    schema: Some(schema(&written_tables()[0])),
                    ..CsvDecodeOptions::default()
                };
                StdinTableReader::csv(options, BATCH_ROWS)
            } else {
                let options = JsonDecodeOptions {
                    schema: Some(schema(&written_tables()[0])),
                    ..JsonDecodeOptions::default()
                };
                StdinTableReader::ndjson(options, BATCH_ROWS)
            };
            let mut failure = None;
            while let Some(t) = reader.next().await {
                if let Err(e) = t {
                    failure = Some(e);
                    break;
                }
            }
            let failure = failure.expect("malformed input ends with an error");
            eprintln!("{failure}");
        }
        "live-csv" | "live-ndjson" => {
            let mut reader = if role == "live-csv" {
                StdinTableReader::csv(CsvDecodeOptions::default(), 1000)
            } else {
                let options = JsonDecodeOptions {
                    schema: Some(schema(&written_tables()[0])),
                    ..JsonDecodeOptions::default()
                };
                StdinTableReader::ndjson(options, 1000)
            };
            // Report the first batch while the writer still holds stdin open.
            let first = reader.next().await.expect("a batch before stdin closes")?;
            println!("first-batch-rows={}", first.n_rows);
            io::stdout().flush()?;
            let mut total = first.n_rows;
            while let Some(t) = reader.next().await {
                total += t?.n_rows;
            }
            println!("total-rows={total}");
        }
        "write-csv" | "write-ndjson" => {
            let tables = written_tables();
            let fields = schema(&tables[0]);
            let mut writer = if role == "write-csv" {
                StdoutTableWriter::csv(fields, CsvEncodeOptions::default())
            } else {
                StdoutTableWriter::ndjson(fields, JsonEncodeOptions::default())
            };
            for t in tables {
                writer.write_table(t, None).await?;
            }
            writer.finish().await?;
        }
        "write-format" => {
            let tables = written_tables();
            let mut writer = StdoutTableWriter::for_format(Format::Csv, schema(&tables[0]), None)?;
            writer.write_all_tables(tables).await?;
        }
        other => panic!("unknown role {other}"),
    }
    Ok(())
}

fn run(role: &str, input: &str) -> Output {
    let mut child = Command::new(env::current_exe().unwrap())
        .env(ROLE, role)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the child process starts");
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(input.as_bytes()).unwrap();
    drop(stdin);
    child.wait_with_output().unwrap()
}

/// Writes `first` to a child reader and keeps its stdin open until the child
/// reports the first batch. Then writes `second` and closes stdin.
fn live(role: &str, first: &str, second: &str) {
    let mut child = Command::new(env::current_exe().unwrap())
        .env(ROLE, role)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the child process starts");
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line.unwrap()).is_err() {
                break;
            }
        }
    });
    stdin.write_all(first.as_bytes()).unwrap();
    stdin.flush().unwrap();
    let line = rx.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| {
        let _ = child.kill();
        panic!("{role}: no batch arrived while stdin was open");
    });
    assert_eq!(line, "first-batch-rows=2", "{role}");
    stdin.write_all(second.as_bytes()).unwrap();
    drop(stdin);
    let total = rx.recv_timeout(Duration::from_secs(20)).expect("the total row count");
    assert_eq!(total, "total-rows=3", "{role}");
    let status = child.wait().unwrap();
    assert!(status.success(), "{role} failed");
}

fn succeeds(role: &str, input: &str) -> String {
    let out = run(role, input);
    assert!(out.status.success(), "{role} failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

fn main() {
    if let Ok(role) = env::var(ROLE) {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        if let Err(e) = runtime.block_on(child(&role)) {
            eprintln!("{role}: {e}");
            std::process::exit(1);
        }
        return;
    }

    succeeds("read-csv", CSV_TEXT);
    succeeds("read-csv-batched", CSV_TEXT);
    succeeds("read-ndjson", NDJSON_TEXT);
    live("live-csv", "id,name\n1,a\n2,b\n", "3,c\n");
    live(
        "live-ndjson",
        "{\"id\":1,\"name\":\"a\"}\n{\"id\":2,\"name\":\"b\"}\n",
        "{\"id\":3,\"name\":\"c\"}\n",
    );
    assert_eq!(succeeds("write-csv", ""), CSV_TEXT);
    assert_eq!(succeeds("write-format", ""), CSV_TEXT);
    let ndjson = succeeds("write-ndjson", "");
    assert_eq!(ndjson.lines().count(), 3, "{ndjson}");
    assert_eq!(ndjson, NDJSON_TEXT);
    let csv = run("read-csv-malformed", "id,name\n1,a\nnot-a-number,b\n");
    assert!(csv.status.success());
    assert!(!csv.stderr.is_empty(), "the CSV error message");
    let json = run("read-ndjson-malformed", "{\"id\":1,\"name\":\"a\"}\n{not json\n");
    assert!(json.status.success());
    assert!(!json.stderr.is_empty(), "the NDJSON error message");
    eprintln!("stdio text formats: ok");
}
