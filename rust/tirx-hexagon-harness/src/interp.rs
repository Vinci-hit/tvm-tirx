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

//! A CPU interpreter of TIRx Hexagon kernels: the Rust port of `interp.py`.
//!
//! This first stage runs the scalar subset on one hardware thread: bindings, serial loops,
//! `while`, `if`, asserts, scalar arithmetic and math calls, tensor loads and stores, tensor
//! allocation with VTCM accounting, bounds checks and the never-written-memory record. A run
//! that reaches anything else (vectors, HVX, DMA, HMX, thread teams) stops with an
//! `unsupported` finding, so its verdict is `incomplete`, never `clean`. With one thread and no
//! asynchronous actor no two accesses can race, so this stage needs no happens-before state.
//!
//! The order of steps, findings and messages follows `interp.py`, so the two engines can be
//! compared on the same kernels (see `harness/diff.py`).

use std::collections::{HashMap, HashSet};

use tvm_ffi::{Any, Array, Bytes, EnumRef, Map, ObjectRefCore, String as FfiString};
use tvm_tirx::ir::prim::*;
use tvm_tirx::ir::{
    AssertStmtObj, BindObj, BreakObj, CallObj, ContinueObj, EvaluateObj, ExprObj, FloatImmObj,
    ForKind, ForObj, IfObj, IntImmObj, OpObj, PrimTypeObj, RegionStmtObj, ReturnObj, SeqStmtObj,
    TensorLoadObj, TensorStoreObj, VarObj, WhileObj,
};
use tvm_tirx::tirx::{Function, TensorType, TensorTypeObj};

use crate::report::{Findings, Json};
use crate::value::{ArithError, BinOp, DType, Scalar, round_to};

/// VTCM of SM8750 (Snapdragon 8 Elite, Hexagon v79), as `api.DEFAULT_VTCM_CAPACITY`.
pub const DEFAULT_VTCM_CAPACITY: i64 = 8 << 20;

/// How a run left the statement it was executing.
enum Stop {
    /// Something the engine cannot model; the run stops with an `unsupported` finding.
    Unsupported {
        what: String,
        at: String,
    },
    /// An error finding already recorded ends the run.
    Stopped,
    StepLimit,
    Break,
    Continue,
    Return,
    /// A malformed kernel or input: raised to Python as an exception.
    Fatal(String),
}

type Flow<T = ()> = Result<T, Stop>;

/// One allocation: its bytes, and which of them the kernel or its inputs have written.
struct Allocation {
    name: String,
    nbytes: usize,
    data: Vec<u8>,
    initialized: Vec<bool>,
}

#[derive(Clone)]
struct TensorValue {
    alloc: usize,
    shape: Vec<i64>,
    dtype: DType,
    strides: Vec<i64>,
}

#[derive(Clone)]
enum Value {
    Scalar(Scalar),
    Tensor(TensorValue),
}

/// The options of a run, as `api.run` takes them.
pub struct Options {
    pub vtcm_capacity: i64,
    pub max_steps: i64,
    pub fill: u8,
}

/// The result of a run, handed back to Python.
pub struct RunOutput {
    pub findings: Findings,
    pub steps: i64,
    pub stopped: bool,
    pub uninit_reads: Vec<String>,
    /// The final bytes of every tensor parameter.
    pub outputs: Vec<(String, Vec<u8>)>,
}

pub struct Interpreter {
    opts: Options,
    findings: Findings,
    env: HashMap<usize, Value>,
    allocs: Vec<Allocation>,
    vtcm_used: i64,
    steps: i64,
    uninit_reads: Vec<String>,
    uninit_seen: HashSet<(&'static str, usize, usize)>,
    rendered: HashMap<usize, String>,
    /// The statement being executed: the place of a load's findings.
    stmt: Option<tvm_tirx::ir::Stmt>,
}

/// The identity of an IR object, for variables and the render cache.
fn key<T: ObjectRefCore>(obj: &T) -> usize {
    tvm_ffi::object::ObjectArc::as_ptr(T::data(obj)) as *const u8 as usize
}

fn obj_key<T>(obj: &T) -> usize {
    obj as *const T as *const u8 as usize
}

fn unsupported<T>(what: impl Into<String>, at: String) -> Flow<T> {
    Err(Stop::Unsupported { what: what.into(), at })
}

fn fatal<T>(message: impl Into<String>) -> Flow<T> {
    Err(Stop::Fatal(message.into()))
}

fn ffi<T>(r: tvm_ffi::Result<T>) -> Flow<T> {
    r.map_err(|e| Stop::Fatal(e.to_string()))
}

/// The scalar dtype of an expression's type, or why it has none.
fn expr_dtype<T: ObjectRefCore>(expr: &T) -> Result<DType, String> {
    let Some(e) = expr.downcast_ref::<ExprObj>() else {
        return Err("not an expression".into());
    };
    let Some(prim) = e.ty.downcast_ref::<PrimTypeObj>() else {
        return Err("an expression of a non-scalar type".into());
    };
    DType::from_dl(prim.dtype.code, prim.dtype.bits, prim.dtype.lanes)
}

fn format_list(items: &[i64]) -> String {
    let parts: Vec<String> = items.iter().map(|v| v.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

fn row_major(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![0; shape.len()];
    let mut acc = 1;
    for k in (0..shape.len()).rev() {
        strides[k] = acc;
        acc *= shape[k];
    }
    strides
}

impl Interpreter {
    pub fn new(opts: Options) -> Self {
        Interpreter {
            opts,
            findings: Findings::default(),
            env: HashMap::new(),
            allocs: Vec::new(),
            vtcm_used: 0,
            steps: 0,
            uninit_reads: Vec::new(),
            uninit_seen: HashSet::new(),
            rendered: HashMap::new(),
            stmt: None,
        }
    }

    // -- rendering ---------------------------------------------------------------------------

    /// One-line source text of an IR node, as `hb.render` prints it (without the file line).
    fn render<T: ObjectRefCore + tvm_ffi::type_traits::AnyCompatible>(
        &mut self,
        node: &T,
    ) -> String {
        let k = key(node);
        if let Some(text) = self.rendered.get(&k) {
            return text.clone();
        }
        let text = match tvm_tirx::script::script(node) {
            Ok(text) => text.as_str().to_string(),
            Err(_) => "?".to_string(),
        };
        let mut lines = Vec::new();
        for line in text.lines() {
            let t = line.trim();
            if t.is_empty() || line.starts_with('#') || line.starts_with("from ") || is_decl(line) {
                continue;
            }
            lines.push(t.to_string());
        }
        let mut text = lines.join(" ");
        if text.chars().count() > 120 {
            text = text.chars().take(117).collect::<String>() + "...";
        }
        self.rendered.insert(k, text.clone());
        text
    }

    fn render_stmt(&mut self) -> String {
        match self.stmt.clone() {
            Some(stmt) => self.render(&stmt),
            None => "?".to_string(),
        }
    }

    // -- running -----------------------------------------------------------------------------

    pub fn run(
        mut self,
        func: &Function,
        inputs: &Map<FfiString, Any>,
    ) -> Result<RunOutput, String> {
        let mut stopped = true;
        let result = (|| -> Flow {
            for param in func.params.iter() {
                self.bind_param(param, inputs)?;
            }
            match self.exec_seq(&func.body) {
                Ok(()) | Err(Stop::Return) => Ok(()),
                Err(other) => Err(other),
            }
        })();
        match result {
            Ok(()) => stopped = false,
            Err(Stop::Unsupported { what, at }) => self.findings.add(
                "unsupported",
                format!("the harness cannot model {what} (at `{at}`); the run stopped there"),
                vec![],
            ),
            Err(Stop::Stopped) => {}
            Err(Stop::StepLimit) => self.findings.add(
                "step_limit",
                format!("the run exceeded {} steps and was stopped", self.opts.max_steps),
                vec![],
            ),
            Err(Stop::Break | Stop::Continue) => {
                return Err("break or continue outside a loop".into());
            }
            Err(Stop::Return) => unreachable!(),
            Err(Stop::Fatal(message)) => return Err(message),
        }
        let mut outputs = Vec::new();
        for param in func.params.iter() {
            if let Some(Value::Tensor(t)) = self.env.get(&key(param)) {
                outputs.push((param.name.as_str().to_string(), self.allocs[t.alloc].data.clone()));
            }
        }
        Ok(RunOutput {
            findings: self.findings,
            steps: self.steps,
            stopped,
            uninit_reads: self.uninit_reads,
            outputs,
        })
    }

    fn bind_param(&mut self, param: &tvm_tirx::ir::Var, inputs: &Map<FfiString, Any>) -> Flow {
        let name = param.name.as_str().to_string();
        let Some(value) = ffi(inputs.get(FfiString::from(name.as_str())))? else {
            return fatal(format!("missing input for parameter {name:?}"));
        };
        if let Some(_ty) = param.ty.downcast_ref::<TensorTypeObj>() {
            let ty: TensorType = ffi(param.ty.clone().try_into())?;
            // A tensor input is [bytes, shape, dtype name], as `native.py` passes it.
            let parts: Array<Any> = ffi(value.try_into())?;
            if parts.len() != 3 {
                return fatal(format!("input {name:?}: expected [bytes, shape, dtype]"));
            }
            let bytes: Bytes = ffi(parts.get(0).unwrap().try_into())?;
            let shape: Array<i64> = ffi(parts.get(1).unwrap().try_into())?;
            let dtype_name: FfiString = ffi(parts.get(2).unwrap().try_into())?;
            let in_shape: Vec<i64> = shape.iter().copied().collect();
            // A symbolic extent such as `n` in `T.Tensor((n, 256))` takes its value from the input.
            for (dim, extent) in ty.shape.iter().zip(in_shape.iter()) {
                if let Some(var) = dim.downcast_ref::<VarObj>() {
                    let k = obj_key(var);
                    if let std::collections::hash_map::Entry::Vacant(e) = self.env.entry(k) {
                        let dt = match expr_dtype(dim) {
                            Ok(dt) => dt,
                            Err(e) => return fatal(e),
                        };
                        e.insert(Value::Scalar(Scalar::from_i128(*extent as i128, dt)));
                    }
                }
            }
            let (shape, dtype, strides) = self.tensor_type_layout(&ty, None)?;
            let ok = Some(dtype) == DType::parse(dtype_name.as_str()) && in_shape == shape;
            if !ok {
                return fatal(format!(
                    "input {name:?} must be {dtype}{}, got {}{}",
                    format_list(&shape),
                    dtype_name.as_str(),
                    format_list(&in_shape)
                ));
            }
            let scope = ty.scope.name().to_string();
            let alloc = self.allocate(&name, &scope, bytes.len(), Some(&bytes))?;
            self.env
                .insert(key(param), Value::Tensor(TensorValue { alloc, shape, dtype, strides }));
        } else {
            let dtype = match expr_dtype(param) {
                Ok(dt) => dt,
                Err(e) => return fatal(format!("parameter {name}: {e}")),
            };
            let scalar = if let Ok(v) = i64::try_from(value.clone()) {
                Scalar::from_i128(v as i128, dtype)
            } else if let Ok(v) = f64::try_from(value.clone()) {
                Scalar::from_f64(v, dtype)
            } else if let Ok(v) = bool::try_from(value.clone()) {
                Scalar::Bool(v).cast(dtype)
            } else {
                return fatal(format!("input {name:?} must be a number"));
            };
            self.env.insert(key(param), Value::Scalar(scalar));
        }
        Ok(())
    }

    fn tensor_type_layout(
        &mut self,
        ty: &TensorType,
        node: Option<&CallObj>,
    ) -> Flow<(Vec<i64>, DType, Vec<i64>)> {
        let mut shape = Vec::new();
        for dim in ty.shape.iter() {
            shape.push(self.eval(dim)?.as_i64());
        }
        if ty.layout.is_some() && !ffi(ty.has_default_layout(None))? {
            let at = match node {
                Some(_) => self.render_stmt(),
                None => "?".to_string(),
            };
            return unsupported("a tensor layout that is not row-major", at);
        }
        let dl = ty.dtype.dtype;
        let dtype = match DType::from_dl(dl.code, dl.bits, dl.lanes) {
            Ok(dt) => dt,
            Err(e) => return unsupported(e, self.render_stmt()),
        };
        let strides = row_major(&shape);
        Ok((shape, dtype, strides))
    }

    fn allocate(
        &mut self,
        name: &str,
        scope: &str,
        nbytes: usize,
        init: Option<&[u8]>,
    ) -> Flow<usize> {
        let mut data = vec![self.opts.fill; nbytes];
        let mut initialized = vec![false; nbytes];
        if let Some(init) = init {
            if init.len() != nbytes {
                return fatal(format!(
                    "input {name:?} has {} bytes, expected {nbytes}",
                    init.len()
                ));
            }
            data.copy_from_slice(init);
            initialized.fill(true);
        }
        self.allocs.push(Allocation { name: name.to_string(), nbytes, data, initialized });
        if scope == "global.vtcm" {
            // The code generator puts each VTCM tensor at a 128-byte aligned offset.
            self.vtcm_used += (nbytes as i64 + 127) / 128 * 128;
            if self.vtcm_used > self.opts.vtcm_capacity {
                self.findings.add(
                    "vtcm_capacity",
                    format!(
                        "VTCM allocations reach {} B after `{name}`, over the capacity of {} B",
                        self.vtcm_used, self.opts.vtcm_capacity
                    ),
                    vec![
                        ("alloc", Json::Str(name.to_string())),
                        (
                            "hint",
                            Json::Str(
                                "Shrink tiles or reuse VTCM buffers; the capacity comes from the target."
                                    .into(),
                            ),
                        ),
                    ],
                );
            }
        }
        Ok(self.allocs.len() - 1)
    }

    fn step(&mut self) -> Flow {
        self.steps += 1;
        if self.steps > self.opts.max_steps { Err(Stop::StepLimit) } else { Ok(()) }
    }

    // -- statements --------------------------------------------------------------------------

    fn exec_seq(&mut self, seq: &tvm_tirx::ir::SeqStmt) -> Flow {
        self.step()?;
        for stmt in seq.seq.iter() {
            self.exec(stmt)?;
        }
        Ok(())
    }

    fn exec(&mut self, stmt: &tvm_tirx::ir::Stmt) -> Flow {
        if let Some(seq) = stmt.downcast_ref::<SeqStmtObj>() {
            self.step()?;
            for s in seq.seq.iter() {
                self.exec(s)?;
            }
            return Ok(());
        }
        self.step()?;
        self.stmt = Some(stmt.clone());
        if let Some(bind) = stmt.downcast_ref::<BindObj>() {
            let value = self.bind_value(bind)?;
            self.env.insert(key(&bind.var), value);
        } else if let Some(f) = stmt.downcast_ref::<ForObj>() {
            if f.kind == ForKind::Parallel {
                return unsupported(
                    "a parallel loop (thread teams are not in the Rust engine yet)",
                    self.render(stmt),
                );
            }
            let begin = self.eval(&f.begin)?.as_i64();
            let end = self.eval(&f.end)?.as_i64();
            let step = self.eval(&f.step)?.as_i64();
            if step == 0 {
                return fatal("range() arg 3 must not be zero");
            }
            let dtype = match expr_dtype(&f.var) {
                Ok(dt) => dt,
                Err(e) => return fatal(e),
            };
            let k = key(&f.var);
            let mut i = begin;
            while (step > 0 && i < end) || (step < 0 && i > end) {
                self.env.insert(k, Value::Scalar(Scalar::from_i128(i as i128, dtype)));
                match self.exec_seq(&f.body) {
                    Ok(()) | Err(Stop::Continue) => {}
                    Err(Stop::Break) => break,
                    Err(other) => return Err(other),
                }
                i += step;
            }
        } else if let Some(r) = stmt.downcast_ref::<RegionStmtObj>() {
            let name = r.op.name.as_str().to_string();
            return unsupported(
                if name == "tirx.parallel_launch" {
                    "parallel_launch (thread teams are not in the Rust engine yet)".to_string()
                } else {
                    format!("statement RegionStmt {name}")
                },
                self.render(stmt),
            );
        } else if let Some(w) = stmt.downcast_ref::<WhileObj>() {
            while self.eval(&w.condition)?.truthy() {
                self.step()?;
                match self.exec_seq(&w.body) {
                    Ok(()) | Err(Stop::Continue) => {}
                    Err(Stop::Break) => break,
                    Err(other) => return Err(other),
                }
            }
        } else if let Some(i) = stmt.downcast_ref::<IfObj>() {
            if self.eval(&i.condition)?.truthy() {
                self.exec_seq(&i.then_case)?;
            } else if let Some(e) = &i.else_case {
                self.exec_seq(e)?;
            }
        } else if let Some(ev) = stmt.downcast_ref::<EvaluateObj>() {
            if let Some(call) = ev.value.downcast_ref::<CallObj>() {
                let name = op_name(call);
                if name.starts_with("tirx.hexagon.dma_") || name.starts_with("tirx.hexagon.hmx_") {
                    return unsupported(
                        format!("{name} (DMA and HMX are not in the Rust engine yet)"),
                        self.render(stmt),
                    );
                }
                if name == "tirx.cpu_parallel_barrier" {
                    // There is no thread team in this engine, so a barrier always has nobody to wait for.
                    let at = self.render(stmt);
                    self.findings.once(
                        "barrier_mismatch",
                        format!(
                            "cpu_parallel_barrier at `{at}` is not inside a parallel_launch region; \
                             there are no other threads to wait for"
                        ),
                        vec![],
                    );
                    return Ok(());
                }
            }
            self.eval_value(&ev.value)?;
        } else if let Some(s) = stmt.downcast_ref::<TensorStoreObj>() {
            self.exec_store(s)?;
        } else if let Some(a) = stmt.downcast_ref::<AssertStmtObj>() {
            if !self.eval(&a.condition)?.truthy() {
                let at = self.render(stmt);
                self.findings.once("assert_failed", format!("assertion failed: `{at}`"), vec![]);
            }
        } else if stmt.downcast_ref::<BreakObj>().is_some() {
            return Err(Stop::Break);
        } else if stmt.downcast_ref::<ContinueObj>().is_some() {
            return Err(Stop::Continue);
        } else if stmt.downcast_ref::<ReturnObj>().is_some() {
            return Err(Stop::Return);
        } else {
            let at = self.render(stmt);
            return unsupported(format!("statement {}", type_key(stmt)), at);
        }
        Ok(())
    }

    fn bind_value(&mut self, bind: &BindObj) -> Flow<Value> {
        if let Some(call) = bind.value.downcast_ref::<CallObj>()
            && op_name(call) == "tirx.alloc_tensor"
        {
            let ty: TensorType = match call.ty.clone().try_into() {
                Ok(ty) => ty,
                Err(_) => return fatal("tirx.alloc_tensor without a tensor type"),
            };
            let (shape, dtype, strides) = self.tensor_type_layout(&ty, Some(call))?;
            let nbytes = shape.iter().product::<i64>() as usize * dtype.bytes();
            let name = bind.var.name.as_str().to_string();
            let scope = ty.scope.name().to_string();
            let alloc = self.allocate(&name, &scope, nbytes, None)?;
            return Ok(Value::Tensor(TensorValue { alloc, shape, dtype, strides }));
        }
        self.eval_value(&bind.value)
    }

    // -- tensors -----------------------------------------------------------------------------

    fn tensor(&mut self, expr: &tvm_tirx::ir::Expr) -> Flow<TensorValue> {
        if let Some(var) = expr.downcast_ref::<VarObj>()
            && let Some(Value::Tensor(t)) = self.env.get(&obj_key(var))
        {
            return Ok(t.clone());
        }
        let at = self.render(expr);
        unsupported(format!("{at} is not a tensor the harness allocated"), at)
    }

    /// Resolve `tensor[indices]` to (tensor, byte offset); the run stops on an index out of bounds.
    fn element<N: ObjectRefCore + tvm_ffi::type_traits::AnyCompatible>(
        &mut self,
        tensor_expr: &tvm_tirx::ir::Expr,
        index_exprs: &Array<tvm_tirx::ir::PrimExpr>,
        node: &N,
    ) -> Flow<(TensorValue, usize)> {
        let tensor = self.tensor(tensor_expr)?;
        let mut flat = Vec::new();
        for index in index_exprs.iter() {
            flat.push(self.eval(index)?.as_i64());
        }
        if flat.len() != tensor.shape.len() {
            let at = self.render(node);
            return unsupported(
                format!("{} indices for a {}-d tensor", flat.len(), tensor.shape.len()),
                at,
            );
        }
        for (i, extent) in flat.iter().zip(tensor.shape.iter()) {
            if *i < 0 || i >= extent {
                let at = self.render(node);
                let name = self.allocs[tensor.alloc].name.clone();
                self.findings.once(
                    "out_of_bounds",
                    format!(
                        "index {} is outside {name}{} at `{at}`",
                        format_list(&flat),
                        format_list(&tensor.shape)
                    ),
                    vec![],
                );
                return Err(Stop::Stopped);
            }
        }
        let elems: i64 = flat.iter().zip(tensor.strides.iter()).map(|(i, s)| i * s).sum();
        let offset = elems as usize * tensor.dtype.bytes();
        Ok((tensor, offset))
    }

    fn check_bounds(&mut self, alloc: usize, lo: usize, hi: usize, what: &str) -> bool {
        let a = &self.allocs[alloc];
        if hi > a.nbytes {
            let message = format!(
                "{what} touches bytes [{lo}, {hi}) of {}, which has {} B",
                a.name, a.nbytes
            );
            let at = self.render_stmt();
            self.findings.once("out_of_bounds", message, vec![("where", Json::Str(at))]);
            return false;
        }
        true
    }

    fn exec_store(&mut self, s: &TensorStoreObj) -> Flow {
        let node = self.stmt.clone().expect("a store is a statement");
        let (tensor, offset) = self.element(&s.dest, &s.indices, &node)?;
        let value = self.eval(&s.value)?.cast(tensor.dtype);
        let size = tensor.dtype.bytes();
        if !self.check_bounds(tensor.alloc, offset, offset + size, "main thread store") {
            return Ok(());
        }
        let a = &mut self.allocs[tensor.alloc];
        value.to_bytes(&mut a.data[offset..offset + size]);
        a.initialized[offset..offset + size].fill(true);
        Ok(())
    }

    fn load(&mut self, load: &TensorLoadObj, expr: &tvm_tirx::ir::PrimExpr) -> Flow<Scalar> {
        let (tensor, offset) = self.element(&load.source, &load.indices, expr)?;
        let size = tensor.dtype.bytes();
        if !self.check_bounds(tensor.alloc, offset, offset + size, "main thread load") {
            return Ok(Scalar::from_i128(0, tensor.dtype));
        }
        if !self.allocs[tensor.alloc].initialized[offset..offset + size].iter().all(|w| *w) {
            self.uninitialized("load", tensor.alloc);
        }
        Ok(Scalar::from_bytes(&self.allocs[tensor.alloc].data[offset..offset + size], tensor.dtype))
    }

    /// Note a read of never-written bytes; `native.run` then checks that it does not matter.
    fn uninitialized(&mut self, op: &'static str, alloc: usize) {
        let stmt_key = self.stmt.as_ref().map(key).unwrap_or(0);
        if !self.uninit_seen.insert((op, alloc, stmt_key)) {
            return;
        }
        let at = self.render_stmt();
        let site = format!("{op} of {} at `{at}`", self.allocs[alloc].name);
        if self.uninit_reads.len() < 4 && !self.uninit_reads.contains(&site) {
            self.uninit_reads.push(site.clone());
        }
        self.findings.once(
            "uninitialized_read",
            format!("{site} reads bytes nothing has written"),
            vec![],
        );
    }

    // -- expressions -------------------------------------------------------------------------

    /// Evaluate an expression that may also be a tensor (the value of a `Bind`).
    fn eval_value(&mut self, expr: &tvm_tirx::ir::Expr) -> Flow<Value> {
        if let Some(var) = expr.downcast_ref::<VarObj>()
            && let Some(v) = self.env.get(&obj_key(var))
        {
            return Ok(v.clone());
        }
        let prim: tvm_tirx::ir::PrimExpr = match expr.clone().try_into() {
            Ok(p) => p,
            Err(_) => {
                // Such as an op evaluated for its effect, with no scalar result.
                let at = self.render(expr);
                let what = match expr.downcast_ref::<CallObj>() {
                    Some(call) => format!("op {}", op_name(call)),
                    None => format!("expression {}", type_key(expr)),
                };
                return unsupported(what, at);
            }
        };
        Ok(Value::Scalar(self.eval(&prim)?))
    }

    fn out_dtype(&mut self, expr: &tvm_tirx::ir::PrimExpr) -> Flow<DType> {
        match expr_dtype(expr) {
            Ok(dt) => Ok(dt),
            Err(e) => {
                let at = self.render(expr);
                unsupported(e, at)
            }
        }
    }

    fn eval(&mut self, expr: &tvm_tirx::ir::PrimExpr) -> Flow<Scalar> {
        if let Some(imm) = expr.downcast_ref::<IntImmObj>() {
            let dt = self.out_dtype(expr)?;
            let Some(v) = imm.value.to_i128() else {
                return fatal("an integer constant wider than 128 bits");
            };
            return Ok(Scalar::from_i128(v, dt));
        }
        if let Some(imm) = expr.downcast_ref::<FloatImmObj>() {
            let dt = self.out_dtype(expr)?;
            return Ok(Scalar::from_f64(imm.value, dt));
        }
        if let Some(var) = expr.downcast_ref::<VarObj>() {
            return match self.env.get(&obj_key(var)) {
                Some(Value::Scalar(s)) => Ok(*s),
                Some(Value::Tensor(_)) => {
                    let at = self.render_stmt();
                    unsupported(format!("tensor {} used as a value", var.name.as_str()), at)
                }
                None => {
                    let at = self.render(expr);
                    unsupported(format!("variable {} has no value", var.name.as_str()), at)
                }
            };
        }
        if let Some(load) = expr.downcast_ref::<TensorLoadObj>() {
            return self.load(load, expr);
        }
        macro_rules! binary {
            ($($obj:ident => $op:ident),* $(,)?) => {
                $(if let Some(e) = expr.downcast_ref::<$obj>() {
                    let a = self.eval(&e.a)?;
                    let b = self.eval(&e.b)?;
                    let out = self.out_dtype(expr)?;
                    return match crate::value::binary(BinOp::$op, a, b, out) {
                        Ok(v) => Ok(v),
                        Err(ArithError::DivisionByZero) => {
                            let at = self.render(expr);
                            unsupported(format!("integer division by zero in `{at}`"), at)
                        }
                        Err(ArithError::Unsupported(what)) => {
                            let at = self.render(expr);
                            unsupported(what, at)
                        }
                    };
                })*
            };
        }
        binary!(
            AddObj => Add, SubObj => Sub, MulObj => Mul, MinObj => Min, MaxObj => Max,
            EQObj => Eq, NEObj => Ne, LTObj => Lt, LEObj => Le, GTObj => Gt, GEObj => Ge,
            BitwiseAndObj => BitAnd, BitwiseOrObj => BitOr, BitwiseXorObj => BitXor,
            LShiftObj => Shl, RShiftObj => Shr,
            DivObj => Div, ModObj => Mod, FloorDivObj => FloorDiv, FloorModObj => FloorMod,
        );
        if let Some(e) = expr.downcast_ref::<AndObj>() {
            let (a, b) = (self.eval(&e.a)?, self.eval(&e.b)?);
            return Ok(Scalar::Bool(a.truthy() && b.truthy()));
        }
        if let Some(e) = expr.downcast_ref::<OrObj>() {
            let (a, b) = (self.eval(&e.a)?, self.eval(&e.b)?);
            return Ok(Scalar::Bool(a.truthy() || b.truthy()));
        }
        if let Some(e) = expr.downcast_ref::<NotObj>() {
            return Ok(Scalar::Bool(!self.eval(&e.a)?.truthy()));
        }
        if let Some(e) = expr.downcast_ref::<BitwiseNotObj>() {
            return Ok(match self.eval(&e.a)? {
                Scalar::Int(v, t) => Scalar::from_i128(!(v as i128), t),
                Scalar::UInt(v, t) => Scalar::from_i128(!(v as i128), t),
                Scalar::Bool(b) => Scalar::Bool(!b),
                Scalar::Float(..) => {
                    let at = self.render(expr);
                    return unsupported("bitwise not of a float", at);
                }
            });
        }
        if let Some(e) = expr.downcast_ref::<CastObj>() {
            let v = self.eval(&e.value)?;
            let out = self.out_dtype(expr)?;
            return Ok(v.cast(out));
        }
        if let Some(e) = expr.downcast_ref::<SelectObj>() {
            // np.where evaluates both arms, so both arms' loads are checked.
            let c = self.eval(&e.condition)?;
            let t = self.eval(&e.true_value)?;
            let f = self.eval(&e.false_value)?;
            return Ok(if c.truthy() { t } else { f });
        }
        if let Some(e) = expr.downcast_ref::<LetObj>() {
            let v = self.eval(&e.value)?;
            self.env.insert(key(&e.var), Value::Scalar(v));
            return self.eval(&e.body);
        }
        if expr.downcast_ref::<RampObj>().is_some()
            || expr.downcast_ref::<BroadcastObj>().is_some()
            || expr.downcast_ref::<ShuffleObj>().is_some()
        {
            let at = self.render(expr);
            return unsupported(
                format!(
                    "vector expression {} (vectors are not in the Rust engine yet)",
                    type_key(expr)
                ),
                at,
            );
        }
        if let Some(call) = expr.downcast_ref::<CallObj>() {
            return self.eval_call(call, expr);
        }
        let at = self.render(expr);
        unsupported(format!("expression {}", type_key(expr)), at)
    }

    fn eval_call(&mut self, call: &CallObj, expr: &tvm_tirx::ir::PrimExpr) -> Flow<Scalar> {
        let name = op_name(call);
        let args: Vec<tvm_tirx::ir::Expr> = call.args.iter().cloned().collect();
        let prim = |e: &tvm_tirx::ir::Expr| -> Flow<tvm_tirx::ir::PrimExpr> {
            e.clone()
                .try_into()
                .map_err(|_| Stop::Fatal(format!("{name}: an argument is not a scalar")))
        };
        match name.as_str() {
            "prim.if_then_else" if args.len() == 3 => {
                let c = self.eval(&prim(&args[0])?)?;
                return if c.truthy() {
                    self.eval(&prim(&args[1])?)
                } else {
                    self.eval(&prim(&args[2])?)
                };
            }
            "prim.likely" if args.len() == 1 => return self.eval(&prim(&args[0])?),
            "prim.pow" if args.len() == 2 => {
                let a = self.eval(&prim(&args[0])?)?;
                let b = self.eval(&prim(&args[1])?)?;
                let out = self.out_dtype(expr)?;
                if a.dtype().is_float() || b.dtype().is_float() {
                    let prec = float_precision(a, b);
                    return Ok(Scalar::from_f64(round_to(a.as_f64().powf(b.as_f64()), prec), out));
                }
                if b.as_i64() < 0 {
                    let at = self.render(expr);
                    return unsupported("an integer to a negative integer power", at);
                }
                let mut r: i128 = 1;
                for _ in 0..b.as_i64().min(128) {
                    r = Scalar::from_i128(r.wrapping_mul(a.as_i64() as i128), a.dtype()).as_i64()
                        as i128;
                }
                return Ok(Scalar::from_i128(r, a.dtype()).cast(out));
            }
            _ => {}
        }
        if let Some(f) = math(&name)
            && args.len() == 1
        {
            let x = self.eval(&prim(&args[0])?)?;
            let out = self.out_dtype(expr)?;
            return Ok(f(x).cast(out));
        }
        let at = self.render(expr);
        let what = if name.starts_with("tirx.hvx.") || name.starts_with("tirx.hexagon.") {
            format!("op {name} (HVX and Hexagon ops are not in the Rust engine yet)")
        } else {
            format!("op {name}")
        };
        unsupported(what, at)
    }
}

/// The precision numpy computes a float operation of `a` and `b` in.
fn float_precision(a: Scalar, b: Scalar) -> u8 {
    match (a.dtype().is_float(), b.dtype().is_float()) {
        (true, true) => a.dtype().bits.max(b.dtype().bits),
        (true, false) => a.dtype().bits,
        (false, true) => b.dtype().bits,
        _ => 64,
    }
}

/// A numpy ufunc of one argument, as `_MATH` in `interp.py` lists them.
fn math(name: &str) -> Option<fn(Scalar) -> Scalar> {
    fn unary(x: Scalar, f: impl Fn(f64) -> f64) -> Scalar {
        let (prec, dt) = match x {
            Scalar::Float(_, t) => (t.bits, t),
            _ => (64, DType::F64),
        };
        Scalar::Float(round_to(f(x.as_f64()), prec), dt)
    }
    fn prec(x: Scalar) -> u8 {
        if x.dtype().is_float() { x.dtype().bits } else { 64 }
    }
    Some(match name {
        "prim.exp" => |x| unary(x, f64::exp),
        "prim.exp2" => |x| unary(x, f64::exp2),
        "prim.log" => |x| unary(x, f64::ln),
        "prim.log2" => |x| unary(x, f64::log2),
        "prim.sqrt" => |x| unary(x, f64::sqrt),
        // (1 / np.sqrt(x)): two roundings.
        "prim.rsqrt" => |x| {
            let p = prec(x);
            unary(x, |v| 1.0 / round_to(v.sqrt(), p))
        },
        "prim.tanh" => |x| unary(x, f64::tanh),
        // 1 / (1 + np.exp(-x)): a rounding after every operation.
        "prim.sigmoid" => |x| {
            let p = prec(x);
            unary(x, |v| 1.0 / round_to(1.0 + round_to((-v).exp(), p), p))
        },
        "prim.fabs" | "prim.abs" => |x| match x {
            Scalar::Int(v, t) => Scalar::from_i128((v as i128).abs(), t),
            Scalar::UInt(..) | Scalar::Bool(_) => x,
            _ => unary(x, f64::abs),
        },
        "prim.floor" => |x| unary(x, f64::floor),
        "prim.ceil" => |x| unary(x, f64::ceil),
        "prim.round" => |x| unary(x, f64::round_ties_even),
        "prim.trunc" => |x| unary(x, f64::trunc),
        "prim.sin" => |x| unary(x, f64::sin),
        "prim.cos" => |x| unary(x, f64::cos),
        _ => return None,
    })
}

fn op_name(call: &CallObj) -> String {
    match call.op.downcast_ref::<OpObj>() {
        Some(op) => op.name.as_str().to_string(),
        None => "<not an op>".to_string(),
    }
}

fn type_key<T: ObjectRefCore>(obj: &T) -> String {
    let key = obj.type_key().to_string();
    // `ir.TensorStore` prints as `TensorStore`, as Python's `type(stmt).__name__`.
    key.rsplit('.').next().unwrap_or(&key).to_string()
}

/// `^\w+ = T\.(Var|dynamic)\(`: a declaration line of the printed script.
fn is_decl(line: &str) -> bool {
    let word_end = line.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(line.len());
    if word_end == 0 {
        return false;
    }
    let rest = &line[word_end..];
    rest.starts_with(" = T.Var(") || rest.starts_with(" = T.dynamic(")
}
