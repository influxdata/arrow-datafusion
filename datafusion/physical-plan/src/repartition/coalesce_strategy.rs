// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Where a [`RepartitionExec`](super::RepartitionExec) coalesces the small batches it
//! splits for each output partition, see `datafusion.execution.repartition_coalesce`.

use std::fmt::{Display, Formatter};

use datafusion_common::config::{ConfigOptions, RepartitionCoalesce};

use crate::Partitioning;

/// Bounds of one bundle of batches in [`RepartitionCoalesce::Deferred`] mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeferredLimits {
    /// Send the bundle once it holds this many rows; 0 means the batch size.
    pub max_rows: usize,
    /// Send the bundle once it holds this many batches.
    pub max_batches: usize,
    /// Send the bundle once its batches report this many bytes.
    pub max_bytes: usize,
}

/// The session settings that decide where a `RepartitionExec` coalesces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepartitionCoalesceConfig {
    /// The requested strategy.
    pub strategy: RepartitionCoalesce,
    /// Local execution budget, `target_partitions`.
    pub capacity: usize,
    /// See `repartition_coalesce_auto_min_gain`.
    pub auto_min_gain: usize,
    /// See `repartition_coalesce_auto_max_fanout`.
    pub auto_max_fanout: usize,
    /// See `repartition_coalesce_deferred_*`.
    pub deferred: DeferredLimits,
    /// `EXPLAIN` shows the strategy of every exchange. False only for the default session
    /// settings, which show it only on exchanges that do not resolve to `auto(consumer)`.
    pub explain_always: bool,
}

impl RepartitionCoalesceConfig {
    /// The settings of `options`, or `None` when `repartition_coalesce` is unset.
    pub fn from_config(options: &ConfigOptions) -> Option<Self> {
        #[cfg(test)]
        let strategy = test_override().or(options.execution.repartition_coalesce);
        #[cfg(not(test))]
        let strategy = options.execution.repartition_coalesce;
        let mut config = Self::with_strategy(options, strategy?);
        let defaults = Self::with_strategy(&ConfigOptions::default(), config.strategy);
        let default_strategy = ConfigOptions::default().execution.repartition_coalesce;
        config.explain_always = Some(config.strategy) != default_strategy
            || config.auto_min_gain != defaults.auto_min_gain
            || config.auto_max_fanout != defaults.auto_max_fanout;
        Some(config)
    }

    /// A configuration forcing `strategy`, with the thresholds of `options`.
    pub fn with_strategy(options: &ConfigOptions, strategy: RepartitionCoalesce) -> Self {
        let execution = &options.execution;
        Self {
            strategy,
            capacity: execution.target_partitions,
            auto_min_gain: execution.repartition_coalesce_auto_min_gain.get(),
            auto_max_fanout: execution.repartition_coalesce_auto_max_fanout.get(),
            deferred: DeferredLimits {
                max_rows: execution.repartition_coalesce_deferred_max_rows,
                max_batches: execution.repartition_coalesce_deferred_max_batches.get(),
                max_bytes: execution.repartition_coalesce_deferred_max_bytes.get(),
            },
            explain_always: true,
        }
    }

    /// A configuration forcing `strategy`, with the default thresholds.
    pub fn forced(strategy: RepartitionCoalesce) -> Self {
        Self::with_strategy(&ConfigOptions::default(), strategy)
    }
}

/// Lets the existing unit tests run in every mode:
/// `DATAFUSION_TEST_REPARTITION_COALESCE=consumer cargo test -p datafusion-physical-plan`.
#[cfg(test)]
fn test_override() -> Option<RepartitionCoalesce> {
    std::env::var("DATAFUSION_TEST_REPARTITION_COALESCE")
        .ok()
        .map(|v| {
            v.parse()
                .expect("valid DATAFUSION_TEST_REPARTITION_COALESCE")
        })
}

/// What one exchange does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoalesceMode {
    /// Existing behaviour: coalesce on the producer side when the exchange is bounded and
    /// unordered, else not at all.
    Producer,
    /// Coalesce in each output stream.
    Consumer,
    /// Send bounded bundles, coalesce in each output stream.
    Deferred(DeferredLimits),
}

/// The strategy chosen for one exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedCoalesce {
    pub(crate) mode: CoalesceMode,
    /// The exchange is a bounded, unordered hash exchange.
    pub(crate) eligible: bool,
    /// The mode was chosen by [`RepartitionCoalesce::Auto`].
    pub(crate) auto: bool,
}

impl ResolvedCoalesce {
    /// Coalescing happens in the output streams.
    pub(crate) fn on_consumer(&self) -> bool {
        !matches!(self.mode, CoalesceMode::Producer)
    }

    /// Choose once, at initialisation, from the exchange's shape and `config`. Ineligible
    /// exchanges and an unset `config` keep the existing path.
    pub(crate) fn resolve(
        config: Option<&RepartitionCoalesceConfig>,
        partitioning: &Partitioning,
        preserve_order: bool,
        unbounded: bool,
        input_partitions: usize,
    ) -> Self {
        let eligible = matches!(partitioning, Partitioning::Hash(..))
            && !preserve_order
            && !unbounded;
        let existing = Self {
            mode: CoalesceMode::Producer,
            eligible,
            auto: false,
        };
        let Some(config) = config else {
            return existing;
        };
        if !eligible {
            return existing;
        }
        let (mode, auto) = match config.strategy {
            RepartitionCoalesce::Producer => (CoalesceMode::Producer, false),
            RepartitionCoalesce::Consumer => (CoalesceMode::Consumer, false),
            RepartitionCoalesce::Deferred => {
                (CoalesceMode::Deferred(config.deferred), false)
            }
            RepartitionCoalesce::Auto => (
                choose_auto(config, input_partitions, partitioning.partition_count()),
                true,
            ),
        };
        Self {
            mode,
            eligible,
            auto,
        }
    }
}

/// The candidate rule of the design: consumer only when the consumer side can run at least
/// `auto_min_gain` times as many tasks as the producer side, and the fan-out is at most
/// `auto_max_fanout`.
fn choose_auto(
    config: &RepartitionCoalesceConfig,
    input_partitions: usize,
    output_partitions: usize,
) -> CoalesceMode {
    let capacity = config.capacity;
    if capacity == 0 {
        return CoalesceMode::Producer;
    }
    let producer_capacity = input_partitions.min(capacity).max(1);
    let consumer_capacity = output_partitions.min(capacity);
    if consumer_capacity < producer_capacity.saturating_mul(config.auto_min_gain) {
        return CoalesceMode::Producer;
    }
    if output_partitions > config.auto_max_fanout {
        return CoalesceMode::Producer;
    }
    CoalesceMode::Consumer
}

impl ResolvedCoalesce {
    /// The result of the default settings on an eligible exchange.
    pub(crate) fn is_default_choice(&self) -> bool {
        self.eligible && self.auto && self.mode == CoalesceMode::Consumer
    }
}

impl Display for ResolvedCoalesce {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if !self.eligible {
            return write!(f, "n/a");
        }
        let mode = match self.mode {
            CoalesceMode::Producer => "producer",
            CoalesceMode::Consumer => "consumer",
            CoalesceMode::Deferred(_) => "deferred",
        };
        if self.auto {
            write!(f, "auto({mode})")
        } else {
            write!(f, "{mode}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_physical_expr::expressions::col;

    fn hash(n: usize) -> Partitioning {
        let schema = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
        Partitioning::Hash(vec![col("a", &schema).unwrap()], n)
    }

    fn auto(capacity: usize, inputs: usize, outputs: usize) -> String {
        auto_with_gain(2, capacity, inputs, outputs)
    }

    fn auto_with_gain(
        gain: usize,
        capacity: usize,
        inputs: usize,
        outputs: usize,
    ) -> String {
        let mut config = RepartitionCoalesceConfig::forced(RepartitionCoalesce::Auto);
        config.capacity = capacity;
        config.auto_min_gain = gain;
        ResolvedCoalesce::resolve(Some(&config), &hash(outputs), false, false, inputs)
            .to_string()
    }

    #[test]
    fn auto_with_the_default_gain_of_one() {
        let gain = ConfigOptions::default()
            .execution
            .repartition_coalesce_auto_min_gain
            .get();
        assert_eq!(gain, 1);
        assert_eq!(auto_with_gain(gain, 96, 96, 96), "auto(consumer)");
        assert_eq!(auto_with_gain(gain, 96, 300, 96), "auto(consumer)");
        assert_eq!(auto_with_gain(gain, 96, 2, 512), "auto(consumer)");
        assert_eq!(auto_with_gain(gain, 96, 2, 513), "auto(producer)");
        // fewer outputs than the producer side can run
        assert_eq!(auto_with_gain(gain, 96, 16, 8), "auto(producer)");
    }

    #[test]
    fn default_settings_are_auto_and_not_explained_always() {
        let options = ConfigOptions::default();
        let config = RepartitionCoalesceConfig::from_config(&options).unwrap();
        assert_eq!(config.strategy, RepartitionCoalesce::Auto);
        assert!(!config.explain_always);

        let mut options = ConfigOptions::default();
        options.execution.repartition_coalesce = Some(RepartitionCoalesce::Consumer);
        assert!(
            RepartitionCoalesceConfig::from_config(&options)
                .unwrap()
                .explain_always
        );
        let mut options = ConfigOptions::default();
        options
            .set(
                "datafusion.execution.repartition_coalesce_auto_min_gain",
                "2",
            )
            .unwrap();
        assert!(
            RepartitionCoalesceConfig::from_config(&options)
                .unwrap()
                .explain_always
        );
    }

    #[test]
    fn auto_follows_the_design_table() {
        assert_eq!(auto(96, 2, 96), "auto(consumer)");
        assert_eq!(auto(96, 96, 96), "auto(producer)");
        assert_eq!(auto(16, 16, 1024), "auto(producer)");
        // gain 8, but fan-out above the default ceiling of 512
        assert_eq!(auto(16, 2, 4096), "auto(producer)");
        // gain exactly at the threshold of 2
        assert_eq!(auto(96, 48, 96), "auto(consumer)");
        assert_eq!(auto(96, 49, 96), "auto(producer)");
    }

    #[test]
    fn ineligible_and_unset() {
        let config = RepartitionCoalesceConfig::forced(RepartitionCoalesce::Consumer);
        let r = |p: &Partitioning, order: bool, unbounded: bool| {
            ResolvedCoalesce::resolve(Some(&config), p, order, unbounded, 2).to_string()
        };
        assert_eq!(r(&hash(4), false, false), "consumer");
        assert_eq!(r(&hash(4), true, false), "n/a");
        assert_eq!(r(&hash(4), false, true), "n/a");
        assert_eq!(r(&Partitioning::RoundRobinBatch(4), false, false), "n/a");
        let unset = ResolvedCoalesce::resolve(None, &hash(4), false, false, 2);
        assert_eq!(unset.mode, CoalesceMode::Producer);
    }
}
