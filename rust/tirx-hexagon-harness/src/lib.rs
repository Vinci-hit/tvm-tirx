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

//! The Hexagon correctness harness of TIRx, in Rust.
//!
//! The Python harness (`tvm_tirx.backend.hexagon.harness`) interprets a TIRx Hexagon kernel on
//! the CPU and checks its numerics, races and DMA/HMX protocol. This crate is its Rust engine,
//! built up in stages; `harness/native.py` loads it as `libtirx_hexagon_harness` and
//! `harness/diff.py` compares it with the Python engine on the same kernels.
//!
//! - [`interp`]: the interpreter (stage 1: the scalar subset on one hardware thread).
//! - [`value`]: scalar dtypes and numpy's arithmetic.
//! - [`report`]: findings, handed to Python's `Report`.
//! - [`vendor`]: modules copied from mlc-ai/tirx-harness, for the later stages: the
//!   partial-order exploration of Synccheck and a byte-interval map.

pub mod interp;
pub mod report;
pub mod value;
pub mod vendor;

use tvm_ffi::{Any, Array, Bytes, Map, Result, String as FfiString};
use tvm_tirx::tirx::Function;

use crate::interp::{DEFAULT_VTCM_CAPACITY, Interpreter, Options};

fn option_i64(options: &Map<FfiString, Any>, name: &str, default: i64) -> Result<i64> {
    match options.get(FfiString::from(name))? {
        Some(value) => i64::try_from(value),
        None => Ok(default),
    }
}

/// Interpret `func` with `inputs` once; the exported entry point `run`.
///
/// `inputs` maps each parameter name to a number, or to `[bytes, shape, dtype]` for a tensor.
/// `options` may hold `vtcm_capacity`, `max_steps` and `fill`. Returns `[meta, outputs]`:
/// `meta` is JSON with `findings`, `steps`, `stopped` and `uninit_reads`, and `outputs` maps each
/// tensor parameter to its final bytes.
pub fn run(
    func: Function,
    inputs: Map<FfiString, Any>,
    options: Map<FfiString, Any>,
) -> Result<Array<Any>> {
    let opts = Options {
        vtcm_capacity: option_i64(&options, "vtcm_capacity", DEFAULT_VTCM_CAPACITY)?,
        max_steps: option_i64(&options, "max_steps", 50_000_000)?,
        fill: option_i64(&options, "fill", 0)? as u8,
    };
    let out = Interpreter::new(opts)
        .run(&func, &inputs)
        .map_err(|message| tvm_ffi::Error::new(tvm_ffi::VALUE_ERROR, &message))?;
    let mut meta = String::from("{\"findings\":");
    out.findings.to_json(&mut meta);
    meta.push_str(&format!(
        ",\"steps\":{},\"stopped\":{},\"uninit_reads\":[",
        out.steps, out.stopped
    ));
    for (i, site) in out.uninit_reads.iter().enumerate() {
        if i > 0 {
            meta.push(',');
        }
        report::write_str(site, &mut meta);
    }
    meta.push_str("]}");
    let outputs: Map<FfiString, Bytes> = out
        .outputs
        .iter()
        .map(|(name, bytes)| (FfiString::from(name.as_str()), Bytes::from(bytes.as_slice())))
        .collect();
    Ok(Array::from_vec(vec![Any::from(FfiString::from(meta.as_str())), Any::from(outputs)]))
}

tvm_ffi::tvm_ffi_dll_export_typed_func!(run, run);
