// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! "The latest row per key" (`ROW_NUMBER() ... = 1`) planned as a sort and a window, and as
//! a per-key top-K (`datafusion.optimizer.enable_window_topn`), over two shapes of input:
//! about one row per key, and many rows per key.

use std::hint::black_box;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, DictionaryArray, Float64Array, StringArray, TimestampNanosecondArray,
};
use arrow::datatypes::{DataType, Field, Int32Type, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use datafusion::datasource::MemTable;
use datafusion::execution::context::SessionContext;
use datafusion::prelude::SessionConfig;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use tokio::runtime::Runtime;

const ROWS: usize = 1 << 20;
const PARTITIONS: usize = 8;
const BATCH_SIZE: usize = 8192;

/// `ROWS` rows over `keys` keys, shuffled, as `PARTITIONS` partitions of
/// `BATCH_SIZE` batches: a dictionary key `k` (as a tag is), a time, a value and a state.
fn table(keys: usize) -> Arc<MemTable> {
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "k",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
        Field::new("t", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        Field::new("v", DataType::Float64, true),
        Field::new("s", DataType::Utf8, true),
    ]));
    let mut rng = StdRng::seed_from_u64(42);
    let mut rows: Vec<(usize, i64)> = (0..ROWS)
        .map(|i| (i % keys, rng.random_range(0..1_000_000_000_000)))
        .collect();
    rows.shuffle(&mut rng);
    let states = ["PICKED_UP", "DELIVERED", "PENDING"];
    let partitions = rows
        .chunks(ROWS / PARTITIONS)
        .map(|part| {
            part.chunks(BATCH_SIZE)
                .map(|chunk| {
                    let names: Vec<String> =
                        chunk.iter().map(|(k, _)| format!("tr-{k:012}")).collect();
                    let k: DictionaryArray<Int32Type> =
                        names.iter().map(|name| Some(name.as_str())).collect();
                    let columns: Vec<ArrayRef> = vec![
                        Arc::new(k),
                        Arc::new(TimestampNanosecondArray::from_iter_values(
                            chunk.iter().map(|(_, t)| *t),
                        )),
                        Arc::new(Float64Array::from_iter_values(
                            chunk.iter().map(|(_, t)| *t as f64),
                        )),
                        Arc::new(StringArray::from_iter_values(
                            chunk.iter().map(|(k, t)| states[(*k + *t as usize) % 3]),
                        )),
                    ];
                    RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()
                })
                .collect()
        })
        .collect();
    Arc::new(MemTable::try_new(schema, partitions).unwrap())
}

fn context(table: Arc<MemTable>, top_n: bool) -> SessionContext {
    let mut config = SessionConfig::new()
        .with_target_partitions(PARTITIONS)
        .with_batch_size(BATCH_SIZE);
    config.options_mut().optimizer.enable_window_topn = top_n;
    let ctx = SessionContext::new_with_config(config);
    ctx.register_table("t", table).unwrap();
    ctx
}

const QUERIES: &[(&str, &str)] = &[
    (
        "rn_eq_1",
        "SELECT k, t, v FROM (SELECT k, t, v, ROW_NUMBER() OVER (PARTITION BY k ORDER BY t DESC) \
         AS rn FROM t) WHERE rn = 1",
    ),
    (
        "rn_eq_1_and_state",
        "SELECT k, t FROM (SELECT k, t, s, ROW_NUMBER() OVER (PARTITION BY k ORDER BY t DESC) \
         AS rn FROM t) WHERE rn = 1 AND s = 'PICKED_UP'",
    ),
    (
        "rn_le_3",
        "SELECT k, t, v FROM (SELECT k, t, v, ROW_NUMBER() OVER (PARTITION BY k ORDER BY t DESC) \
         AS rn FROM t) WHERE rn <= 3",
    ),
];

fn window_topn(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();
    // About one row per key (1.05), as q05's `trId`; and 512 rows per key, as q02's
    // `transporterId`.
    for (shape, keys) in [
        ("keys_near_rows", ROWS * 20 / 21),
        ("many_rows_per_key", ROWS / 512),
    ] {
        let table = table(keys);
        let mut group = c.benchmark_group(format!("window_topn/{shape}"));
        group.sample_size(10);
        for (name, sql) in QUERIES {
            for (plan, top_n) in [("sort_window", false), ("top_n", true)] {
                let ctx = context(Arc::clone(&table), top_n);
                group.bench_function(BenchmarkId::new(*name, plan), |b| {
                    b.iter(|| {
                        let df = rt.block_on(ctx.sql(sql)).unwrap();
                        black_box(rt.block_on(df.collect()).unwrap())
                    })
                });
            }
        }
        group.finish();
    }
}

criterion_group!(benches, window_topn);
criterion_main!(benches);
