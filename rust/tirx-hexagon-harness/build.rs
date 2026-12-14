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

//! Let `cargo test` find the TIRx libraries at run time, as the `tvm-tirx` crate's build script
//! does for its own tests: the loader path gets the directories `tvm-tirx-config --libdir` and
//! `tvm-ffi-config --libdir` print. Linking is the `tvm-tirx` crate's business.

use std::env;
use std::process::Command;

fn lib_dir(config: &str) -> Option<String> {
    let output = Command::new(config).arg("--libdir").output().ok()?;
    let dir = String::from_utf8(output.stdout).ok()?.trim().to_string();
    (output.status.success() && !dir.is_empty()).then_some(dir)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PATH");
    let loader_var = match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("windows") => "PATH",
        Ok("macos") => "DYLD_LIBRARY_PATH",
        _ => "LD_LIBRARY_PATH",
    };
    if loader_var != "PATH" {
        println!("cargo:rerun-if-env-changed={loader_var}");
    }
    let mut dirs: Vec<String> =
        ["tvm-ffi-config", "tvm-tirx-config"].into_iter().filter_map(lib_dir).collect();
    if dirs.is_empty() {
        return;
    }
    if let Ok(prev) = env::var(loader_var)
        && !prev.is_empty()
    {
        dirs.insert(0, prev);
    }
    let sep = if loader_var == "PATH" { ";" } else { ":" };
    println!("cargo:rustc-env={loader_var}={}", dirs.join(sep));
}
