// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The [`RepartitionCoalesceStrategy`] rule records the session's
//! `datafusion.execution.repartition_coalesce` settings on every [`RepartitionExec`], so
//! that `EXPLAIN` shows the strategy each exchange uses.

use std::sync::Arc;

use crate::PhysicalOptimizerRule;

use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::repartition::{RepartitionCoalesceConfig, RepartitionExec};

/// Sets [`RepartitionExec::with_coalesce_config`] from the session when
/// `datafusion.execution.repartition_coalesce` is set; otherwise leaves the plan as it is.
#[derive(Default, Debug)]
pub struct RepartitionCoalesceStrategy {}

impl RepartitionCoalesceStrategy {
    /// Create the rule.
    pub fn new() -> Self {
        Self {}
    }
}

impl PhysicalOptimizerRule for RepartitionCoalesceStrategy {
    fn name(&self) -> &str {
        "RepartitionCoalesceStrategy"
    }

    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Some(coalesce) = RepartitionCoalesceConfig::from_config(config) else {
            return Ok(plan);
        };
        plan.transform_up(|plan| {
            let Some(repartition) = plan.downcast_ref::<RepartitionExec>() else {
                return Ok(Transformed::no(plan));
            };
            if repartition.coalesce_config() == Some(&coalesce) {
                return Ok(Transformed::no(plan));
            }
            Ok(Transformed::yes(Arc::new(
                repartition.clone().with_coalesce_config(coalesce),
            )))
        })
        .map(|t| t.data)
    }

    fn schema_check(&self) -> bool {
        true
    }
}
