// Benchmark of FileTableReader::read_batch_into against load_table. Not for
// commit.
use std::time::Instant;

use lightstream::models::readers::ipc::file_table::FileTableReader;
use lightstream::models::streams::stream_arena::StreamArena;
use lightstream::models::writers::ipc::table::write_tables_to_file;
use minarrow::traits::consolidate::Consolidate;
use minarrow::{SuperTableV, TableV};
use minarrow::{
    Array, ArrowType, Bitmask, BooleanArray, Buffer, Field, FieldArray, FloatArray, IntegerArray, StringArray, Table, Vec64,
};

/// A table of `rows` rows of a nullable integer, a float, a nullable string
/// and a nullable boolean column, with values offset by `base`.
fn table(rows: usize, base: i64) -> Table {
    let mask = Bitmask::from_bools(&(0..rows).map(|i| i % 7 != 3).collect::<Vec<_>>());
    let ints: Vec64<i64> = (0..rows as i64).map(|i| base + i).collect();
    let floats: Vec64<f64> = (0..rows).map(|i| i as f64 / 4.0).collect();
    let texts: Vec<String> = (0..rows).map(|i| format!("text {}", (base as usize + i) % 997)).collect();
    let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let flags = Bitmask::from_bools(&(0..rows).map(|i| i % 3 == 0).collect::<Vec<_>>());
    Table::new(
        "bench",
        Some(vec![
            FieldArray::new(
                Field::new("int", ArrowType::Int64, true, None),
                Array::from_int64(IntegerArray { data: Buffer::from(ints), null_mask: Some(mask.clone()) }),
            ),
            FieldArray::new(
                Field::new("float", ArrowType::Float64, false, None),
                Array::from_float64(FloatArray { data: Buffer::from(floats), null_mask: None }),
            ),
            FieldArray::new(
                Field::new("text", ArrowType::String, true, None),
                Array::from_string32(StringArray::from_vec(text_refs, Some(mask.clone()))),
            ),
            FieldArray::new(
                Field::new("flag", ArrowType::Boolean, true, None),
                Array::from_bool(BooleanArray::new(flags, Some(mask))),
            ),
        ]),
    )
}

fn median(label: &str, mut run: impl FnMut() -> usize) {
    let mut times = Vec::new();
    let mut rows = 0;
    for _ in 0..15 {
        let start = Instant::now();
        rows = run();
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{label:<52} median {:>8.2} ms  p10 {:>8.2} ms  rows {rows}", times[7], times[1]);
}

fn main() {
    let dir = std::env::current_dir().unwrap().join("target/ab_batch_arena");
    std::fs::create_dir_all(&dir).unwrap();
    let base_path = dir.join("base.arrow").to_string_lossy().to_string();
    let segment_path = dir.join("segment.arrow").to_string_lossy().to_string();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    for (path, table) in [(&base_path, table(4_000_000, 0)), (&segment_path, table(1_000, 10_000_000))] {
        let schema: Vec<Field> = table.schema().iter().map(|field| (**field).clone()).collect();
        runtime.block_on(write_tables_to_file(path, &[table], schema)).unwrap();
    }
    let base = FileTableReader::open(&base_path).unwrap();
    let segment = FileTableReader::open(&segment_path).unwrap();

    // A one-row edit at row 2,000,001 and an insert of 1,000 rows at row
    // 3,000,003, as a segmented payload reads them
    let pieces: Vec<(usize, std::ops::Range<usize>)> = vec![
        (0, 0..2_000_001),
        (1, 0..1),
        (0, 2_000_002..3_000_003),
        (1, 0..1_000),
        (0, 3_000_003..4_000_000),
    ];
    let assemble = |tables: [&Table; 2]| {
        let slices: Vec<TableV> = pieces.iter().map(|(file, rows)| tables[*file].slice(rows.start, rows.len())).collect();
        let len = slices.iter().map(|slice| slice.n_rows()).sum();
        SuperTableV { slices, len }.consolidate().n_rows
    };
    // The two restores produce the same rows, checked on every row
    {
        let fields: Vec<Field> = base.schema().iter().map(|field| (**field).clone()).collect();
        let columns: Vec<Vec<(&FileTableReader, usize, std::ops::Range<usize>)>> = (0..fields.len())
            .map(|column| {
                pieces.iter().map(|(file, rows)| (if *file == 0 { &base } else { &segment }, column, rows.clone())).collect()
            })
            .collect();
        let ranges = FileTableReader::read_column_ranges("payload", &fields, &columns).unwrap();
        let (base_table, segment_table) = (base.load_table().unwrap(), segment.load_table().unwrap());
        let slices: Vec<TableV> = pieces
            .iter()
            .map(|(file, rows)| [&base_table, &segment_table][*file].slice(rows.start, rows.len()))
            .collect();
        let len = slices.iter().map(|slice| slice.n_rows()).sum();
        let consolidated = SuperTableV { slices, len }.consolidate();
        assert_eq!(ranges.n_rows, consolidated.n_rows);
        for (a, b) in ranges.cols.iter().zip(&consolidated.cols) {
            for row in 0..ranges.n_rows {
                let null = |array: &minarrow::Array| array.null_mask().is_some_and(|mask| !mask.get(row));
                assert_eq!(null(&a.array), null(&b.array), "null of {} at row {row}", b.field.name);
                if !null(&b.array) {
                    assert_eq!(a.array.value_to_string(row), b.array.value_to_string(row), "{} at row {row}", b.field.name);
                }
            }
        }
        println!("read_column_ranges matches the consolidated restore on all {} rows", ranges.n_rows);
    }
    for round in 0..3 {
        median("restore now: load_table each file, consolidate", || {
            let (base_table, segment_table) = (base.load_table().unwrap(), segment.load_table().unwrap());
            assemble([&base_table, &segment_table])
        });
        median("restore now, fresh readers: load_table, consolidate", || {
            let (base, segment) = (FileTableReader::open(&base_path).unwrap(), FileTableReader::open(&segment_path).unwrap());
            let (base_table, segment_table) = (base.load_table().unwrap(), segment.load_table().unwrap());
            assemble([&base_table, &segment_table])
        });
        median("restore, fresh readers: read_batch_into, consolidate", || {
            let (base, segment) = (FileTableReader::open(&base_path).unwrap(), FileTableReader::open(&segment_path).unwrap());
            let mut arena = StreamArena::new();
            let base_table = base.read_batch_into(0, &mut arena).unwrap();
            let segment_table = segment.read_batch_into(0, &mut arena).unwrap();
            assemble([&base_table, &segment_table])
        });
        median("restore, fresh readers: read_column_ranges", || {
            let (base, segment) = (FileTableReader::open(&base_path).unwrap(), FileTableReader::open(&segment_path).unwrap());
            let fields: Vec<Field> = base.schema().iter().map(|field| (**field).clone()).collect();
            let columns: Vec<Vec<(&FileTableReader, usize, std::ops::Range<usize>)>> = (0..fields.len())
                .map(|column| {
                    pieces.iter().map(|(file, rows)| (if *file == 0 { &base } else { &segment }, column, rows.clone())).collect()
                })
                .collect();
            FileTableReader::read_column_ranges("payload", &fields, &columns).unwrap().n_rows
        });
        median("restore: read_batch_into one arena, consolidate", || {
            let mut arena = StreamArena::new();
            let base_table = base.read_batch_into(0, &mut arena).unwrap();
            let segment_table = segment.read_batch_into(0, &mut arena).unwrap();
            assemble([&base_table, &segment_table])
        });
        println!("round {round}");
        median("load_table, base", || base.load_table().unwrap().n_rows);
        median("read_batch_into a fresh arena, base", || {
            let mut arena = StreamArena::new();
            base.read_batch_into(0, &mut arena).unwrap().n_rows
        });
        let mut reused = StreamArena::new();
        median("read_batch_into a reused arena, base", || {
            reused.recycle_if_free();
            base.read_batch_into(0, &mut reused).unwrap().n_rows
        });
        median("load_table, base and segment", || base.load_table().unwrap().n_rows + segment.load_table().unwrap().n_rows);
        median("read_batch_into one fresh arena, base and segment", || {
            let mut arena = StreamArena::new();
            base.read_batch_into(0, &mut arena).unwrap().n_rows + segment.read_batch_into(0, &mut arena).unwrap().n_rows
        });
    }
}
