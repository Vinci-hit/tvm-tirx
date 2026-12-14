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

//! Findings of a run, handed to Python as JSON.
//!
//! The Python [`Report`] (`report.py`) owns statuses, verdicts and finding ids; a run here only
//! lists `(kind, message, details)` in the order it found them, and the Python side adds each
//! one, so deduplication and verdicts are the same for both engines.

use std::collections::HashSet;
use std::fmt::Write;

/// A JSON value, enough for finding details.
#[derive(Clone, Debug)]
pub enum Json {
    Int(i64),
    Str(String),
    Bool(bool),
    List(Vec<Json>),
}

impl Json {
    pub fn write(&self, out: &mut String) {
        match self {
            Json::Int(v) => {
                let _ = write!(out, "{v}");
            }
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Str(s) => write_str(s, out),
            Json::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
        }
    }
}

pub fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The finding kinds this engine emits; each is a key of `FINDING_KINDS` in `report.py`.
pub const KINDS: &[&str] = &[
    "out_of_bounds",
    "vtcm_capacity",
    "uninitialized_read",
    "barrier_mismatch",
    "assert_failed",
    "unsupported",
    "step_limit",
];

#[derive(Clone, Debug)]
pub struct Finding {
    pub kind: &'static str,
    pub message: String,
    pub details: Vec<(&'static str, Json)>,
}

/// The findings of one run.
#[derive(Default)]
pub struct Findings {
    items: Vec<Finding>,
    once: HashSet<(&'static str, String)>,
}

impl Findings {
    pub fn add(&mut self, kind: &'static str, message: String, details: Vec<(&'static str, Json)>) {
        debug_assert!(KINDS.contains(&kind), "unknown finding kind {kind}");
        self.items.push(Finding { kind, message, details });
    }

    /// Add a finding unless one of the same kind and message was added (`Interpreter._once`).
    pub fn once(
        &mut self,
        kind: &'static str,
        message: String,
        details: Vec<(&'static str, Json)>,
    ) {
        if self.once.insert((kind, message.clone())) {
            self.add(kind, message, details);
        }
    }

    pub fn items(&self) -> &[Finding] {
        &self.items
    }

    pub fn to_json(&self, out: &mut String) {
        out.push('[');
        for (i, f) in self.items.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"kind\":");
            write_str(f.kind, out);
            out.push_str(",\"message\":");
            write_str(&f.message, out);
            out.push_str(",\"details\":{");
            for (j, (k, v)) in f.details.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                write_str(k, out);
                out.push(':');
                v.write(out);
            }
            out.push_str("}}");
        }
        out.push(']');
    }
}
