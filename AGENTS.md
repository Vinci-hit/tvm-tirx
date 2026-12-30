<!--- Licensed to the Apache Software Foundation (ASF) under one -->
<!--- or more contributor license agreements.  See the NOTICE file -->
<!--- distributed with this work for additional information -->
<!--- regarding copyright ownership.  The ASF licenses this file -->
<!--- to you under the Apache License, Version 2.0 (the -->
<!--- "License"); you may not use this file except in compliance -->
<!--- with the License.  You may obtain a copy of the License at -->

<!---   http://www.apache.org/licenses/LICENSE-2.0 -->

<!--- Unless required by applicable law or agreed to in writing, -->
<!--- software distributed under the License is distributed on an -->
<!--- "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY -->
<!--- KIND, either express or implied.  See the License for the -->
<!--- specific language governing permissions and limitations -->
<!--- under the License. -->

# AGENTS.md — TVM TIRx

## What is this project?

TIRx is a compiler foundation for development of ML compilers and agentic compiler
harnesses. It provides shared IR infrastructure, symbolic analysis, program
transformations, code generation, and runtime support. TIRx gives developers and
agents direct access to compiler internals, from shared abstractions to
implementation details. Its components are designed for inspection,
customization, and composition, making it easy to build new compilers and
harnesses on top. The Python package is `tvm_tirx`; the distribution is
`apache-tvm-tirx`.

## Repository layout

```text
include/tvm/        C++ public headers (ir, sym, tirx, target, runtime, backends)
src/                C++ compiler and runtime implementations
python/tvm_tirx/    Python package and reflected C++ bindings
rust/tvm-tirx/      Rust crate: IR, analysis, passes, and extension APIs
tests/cpp/          GoogleTest C++ tests
tests/python/       pytest tests organized by owning namespace and backend
tests/lint/         ASF header and file-type checks
tests/scripts/      Build, wheel, test, and documentation entry points
docs/               Sphinx Python reference and autosummary templates
cmake/              Build modules, dependency finders, and package configuration
3rdparty/           TVM FFI submodule and compiler support code
ci/jenkins/         Unified Linux ARM, GPU, and EXTRA pipeline
ci/wheel/           Wheel-build support
.github/            GitHub Actions and reusable build actions
```

## Building

Run commands from the repository root. `uv sync` creates and manages the project
`.venv`; use `uv run --no-sync` to run commands in that environment.

### Prerequisites

- Python 3.10+, a C++20 compiler, Git, and uv.
- Initialize dependencies: `git submodule update --init --recursive`.
- Install the relevant device SDK when enabling a device runtime.

### Python editable install (primary workflow)

```bash
uv sync --no-default-groups
```

Re-run the editable install after changing C++ code or build configuration.
Pure Python edits are reflected immediately.

Pass native build settings through `CMAKE_ARGS`, for example:

```bash
CMAKE_ARGS="-DTVM_TIRX_USE_LLVM=ON -DTVM_TIRX_USE_CUDA=OFF" \
  uv sync --no-default-groups --reinstall-package apache-tvm-tirx
```

The main switches are `TVM_TIRX_USE_LLVM`, `TVM_TIRX_USE_CUDA`,
`TVM_TIRX_USE_Z3`, `TVM_TIRX_USE_RUST`, and `TVM_TIRX_BUILD_TESTS`. Device
runtimes such as Metal, ROCm, Vulkan, and OpenCL have their own
`TVM_TIRX_USE_*` options.

### C++-only build

```bash
uv sync --only-group build
uv run --no-sync cmake -S . -B build_cpp -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
uv run --no-sync cmake --build build_cpp --parallel --config RelWithDebInfo --target tvm_tirx_compiler
```

The `runtime` target builds the core runtime and enabled device runtimes.

## Testing

### C++ tests

```bash
uv sync --only-group build
uv run --no-sync cmake -S . -B build_test -G Ninja -DTVM_TIRX_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Debug
uv run --no-sync cmake --build build_test --parallel --config Debug --target tirx_cpptest
uv run --no-sync ctest --test-dir build_test -C Debug --output-on-failure
```

CMake uses an installed GoogleTest package when available and fetches it otherwise.

### Python tests

Install the test dependencies and editable package:

```bash
uv sync --no-default-groups --group test
uv run --no-sync pytest -v tests/python -m "not gpu"
uv run --no-sync pytest -v tests/python/ir/test_type.py
```

Run the relevant GPU tests on a machine with the matching runtime and hardware.
For CUDA tests, add `--group cuda` to the sync command above:

```bash
uv run --no-sync pytest -v tests/python -m gpu
```

Start with the tests for the changed component. Device and architecture skips
describe missing coverage; they do not demonstrate that a backend works.

### Rust crate

`rust/` is a Cargo workspace; its crate `rust/tvm-tirx` (`tvm-tirx`) builds over the initialized
`3rdparty/tvm-ffi/rust` submodule sources. Release CI requires the submodule
on an exact TVM FFI release tag and rewrites the dependency to that exact
crates.io version before packaging or publishing. The Rust definitions of
the IR objects are generated by `tvm-ffi-stubgen` from the reflection of
`libtvm_tirx_compiler`, between `tvm-ffi-stubgen(begin)` and `(end)` markers.
They share the ABI layout of the C++ objects: `#[repr(C)]` structs with the
C++ field offsets, whose size and alignment are checked at compile time.
`--check` below verifies that they match the build. The crate links
`libtvm_tirx_compiler` from the directory `tvm-tirx-config --libdir` prints,
so build TIRx first. Its build script needs `tvm-ffi-config` and
`tvm-tirx-config` on `PATH`, which `uv run` provides after the editable
install:

```bash
uv run --no-sync tvm-ffi-stubgen rust/tvm-tirx/src --target rust --dlls build/lib/libtvm_tirx_compiler.so --check
uv run --no-sync cargo fmt --check --manifest-path rust/Cargo.toml
uv run --no-sync cargo test --manifest-path rust/Cargo.toml
```

The editable install also builds the crate as `libtvm_tirx_rust` when it finds a
cargo as new as the crate's `rust-version` (`TVM_TIRX_USE_RUST=AUTO`; rustup's
cargo is preferred). `import tvm_tirx` loads it and registers the operators and types
of its static init blocks, so re-run the editable install after changing them.

## Linting

### Pre-commit (primary lint workflow)

```bash
uv sync --only-group lint
uv run --no-sync pre-commit run --all-files
uv run --no-sync pre-commit run --files path/to/changed_file
```

Hooks include ASF headers, file types, whitespace, YAML/TOML checks, `ruff`,
and `clang-format`. CUDA launch changes also check generated files.

## Code conventions

### C++

- Source files use `.cc`; headers use `.h`.
- Follow `.clang-format`: Google style, 100 columns, pointer-left (`int* ptr`).
- Keep declarations and implementations in their owning IR, runtime, or backend layer.
- Header guards follow the existing `TVM_<PATH>_H_` pattern.
- IR objects use a `FooObj` data class and a `Foo` reference wrapper.
  Declare runtime type information with `TVM_FFI_DECLARE_OBJECT_INFO` or its
  final variant, and expose fields through `ffi::reflection::ObjectDef`.
- Use the existing TVM FFI error and reference-management conventions.
- Public APIs use Doxygen comments. Retain Apache 2.0 license headers.

### Python

- Import the standalone package as `tvm_tirx`.
- Follow the repository's `ruff` configuration: 100 columns and double quotes.
- Bind reflected objects with `@tvm_ffi.register_object("type.Key")`.
- Keep Python exports, reflected C++ APIs, and reference documentation consistent.
- Place tests beside the corresponding namespace or backend tests.

### Commit messages

Use the existing tag-based style, for example `[FIX]`, `[REFACTOR]`, `[FEAT]`,
`[DOCS]`, or `[CI]`, followed by a concise description of the change.

## Key architecture concepts

- **IR**: `tvm_tirx.ir` owns shared expressions, types, statements, functions,
  modules, and source locations.
- **TIRx**: `tvm_tirx.tirx` adds tensor-program constructs, layouts, analysis,
  and lowering passes on top of the shared IR.
- **Symbolic analysis**: `tvm_tirx.sym` owns simplification and symbolic reasoning.
- **Script**: shared parsing and printing live in `tvm_tirx.script`; the TIRx
  dialect provides its builders and tensor-program syntax.
- **Backends**: `tvm_tirx.backend` contains target-specific operations,
  transformations, code generation, and runtime support.
- **Runtime and FFI**: TVM FFI supplies objects, reflection, and packed function
  calls. TIRx supplies its compiler library and device-aware runtime.

## Documentation

Install the documentation dependencies and editable package, then build:

```bash
uv sync --no-default-groups --group docs
uv run --no-sync python -m sphinx -b html -W docs docs/_build/html
```

Use standard RST and autosummary templates. Keep public namespace labels fully
qualified and related namespaces adjacent in the Python API navigation.

## CI

GitHub Actions runs macOS and Windows checks and a separate lint workflow.
Jenkins uses `ci/jenkins/jenkinsfile.groovy` for parallel ARM, GPU, and EXTRA
branches. GPU builds one CUDA wheel for CPU tests, GPU tests, and documentation. ARM runs
the Rust unit tests; CUDA queries are skipped when its runtime is unavailable.
EXTRA builds alternate GPU backends without tests. Executable entry points are
in `tests/scripts/`.

## Hexagon backend strategy & agent workflow

Before making changes under `python/tvm_tirx/backend/hexagon/`, `src/backend/hexagon/`, or
`rust/tirx-hexagon-harness/`, read:

1. `python/tvm_tirx/backend/hexagon/AGENT_PLAYBOOK.md` — SM8750 / v79 hardware card, 4-stage
   authoring SOP, and canonical operator archetypes (also packaged as
   `.agents/skills/hexagon-kernel/SKILL.md`).
2. `python/tvm_tirx/backend/hexagon/knowledge/PROVEN_KERNELS.md` — verified SM8750
   high-performance operator blueprints (`FLASH_ATTN_EXT`, `MUL_MAT` W8A8 Prefill & HVX Decode,
   HVX streaming library, Inline HMX IR, Gated RMS LUT, HMX drop-in `W_DEQ`/`O_PROC`, VTCM
   online `H64`/`H128` rotation, fused SSM Conv+SiLU+Norm, flat `Q5_0 GET_ROWS`, static
   pre-quantized W8A8 HMX & pure-VTCM HMX peaks, static W8A8 `Conv2d 3×3`, and drone perception
   HVX suite: `DepthwiseConv2d`, `GridSample`, `Stereo CostVolume`) to clone/adapt directly.
3. `python/tvm_tirx/backend/hexagon/knowledge/POSTMORTEMS.md` — living registry of distilled
   Hexagon failure experiences & anti-patterns (`PM-001`..`PM-024`).
4. `python/tvm_tirx/backend/hexagon/STRATEGY.md` and `lite/README.md` — backend roadmap and
   `hxl` instruction-level DSL reference.

Key guardrails:

- **Freeze CPU harness expansion**: do not add unrelated features to `backend/hexagon/harness/` or
  `rust/tirx-hexagon-harness/` (minimal bugfixes/unblocks for active kernel IR primitives only).
- **Dynamic shapes & inline HMX IR**: author new production LLM ops with runtime `PrimVar`
  dimensions, `backend="c"` (keeping `backend="llvm"` default intact), and inline HMX IR
  (`hxl.hmx_task` + `hxl.hmx.*`) rather than adding new hardcoded HMX C shims.
- **4-stage hardware-first discipline**: every Hexagon kernel/optimization must pass
  (1) `@hxl.kernel` static gates (VTCM budget, `check_well_formed`, `check_contract`,
  `check_hvx_formats`), (2) `kernel.check(...)` host numerics + race + `0xFF` poison check,
  (3) `backend="c"` SDK compilation + `python -m tvm_tirx.backend.hexagon.inspect_asm` loop/spill
  check, and (4) SM8750 double-precision CPU-reference gate before claiming speedups.
- **Continuous knowledge-base updates**: always append newly discovered failures/regressions to
  `knowledge/POSTMORTEMS.md` and newly verified SM8750 high-performance operators to
  `knowledge/PROVEN_KERNELS.md`.

## Further reading

- `python/tvm_tirx/backend/hexagon/AGENT_PLAYBOOK.md` — Hexagon agent authoring SOP and SM8750 tuning manual.
- `python/tvm_tirx/backend/hexagon/knowledge/PROVEN_KERNELS.md` — Proven SM8750 operator blueprints.
- `python/tvm_tirx/backend/hexagon/knowledge/POSTMORTEMS.md` — Distilled Hexagon failure & anti-pattern registry.
- `python/tvm_tirx/backend/hexagon/STRATEGY.md` — Hexagon backend roadmap and guardrails.
- `docs/README.md` — local documentation build.
- `docs/reference/python/index.rst` — public Python API organization.
- `pyproject.toml` — package metadata, dependency groups, and Python tooling.
- `CMakeLists.txt` — native targets and configuration options.
