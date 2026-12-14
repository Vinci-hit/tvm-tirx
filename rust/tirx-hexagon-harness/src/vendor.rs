/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

//! Modules copied from mlc-ai/tirx-harness (Apache-2.0), unchanged but for a header; see
//! `vendor/README.md`. Both are self-contained: neither names anything else of that crate.

#[rustfmt::skip]
#[allow(dead_code, clippy::all)]
pub mod sync_partial_order;
#[rustfmt::skip]
#[allow(dead_code, clippy::all)]
pub mod transactional_interval_map;
