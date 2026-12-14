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

//! Scalar element types and values, with numpy's arithmetic, as the Python interpreter
//! (`interp.py`) computes with numpy scalars.
//!
//! Every value carries its dtype. Floats are held as `f64` already rounded to their own
//! precision, so one IEEE operation of `f64` followed by a rounding to `f32` or `f16` gives the
//! correctly rounded `f32`/`f16` result that numpy gives (53 bits are more than twice 24 + 2).

use std::fmt;

/// The kind of a scalar dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Int,
    UInt,
    Float,
    Bool,
}

/// A scalar element type that numpy has: `int8`..`int64`, `uint8`..`uint64`, `float16`,
/// `float32`, `float64` and `bool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DType {
    pub kind: Kind,
    pub bits: u8,
}

/// DLPack type codes.
const DL_INT: u8 = 0;
const DL_UINT: u8 = 1;
const DL_FLOAT: u8 = 2;
const DL_BFLOAT: u8 = 4;
const DL_BOOL: u8 = 6;

impl DType {
    pub const BOOL: DType = DType { kind: Kind::Bool, bits: 8 };
    pub const I64: DType = DType { kind: Kind::Int, bits: 64 };
    pub const F64: DType = DType { kind: Kind::Float, bits: 64 };

    /// The dtype of a DLPack type, or why the harness cannot hold it.
    pub fn from_dl(code: u8, bits: u8, lanes: u16) -> Result<DType, String> {
        let name = dl_name(code, bits, lanes);
        if lanes != 1 {
            return Err(format!("vector dtype {name}"));
        }
        let kind = match code {
            DL_INT if matches!(bits, 8 | 16 | 32 | 64) => Kind::Int,
            DL_UINT if bits == 1 => return Ok(DType::BOOL),
            DL_UINT if matches!(bits, 8 | 16 | 32 | 64) => Kind::UInt,
            DL_FLOAT if matches!(bits, 16 | 32 | 64) => Kind::Float,
            DL_BOOL => return Ok(DType::BOOL),
            _ => return Err(format!("dtype {name} (not in the Rust engine yet)")),
        };
        Ok(DType { kind, bits })
    }

    /// The numpy name of the dtype, such as `float32`.
    pub fn parse(name: &str) -> Option<DType> {
        let (kind, rest) = if let Some(rest) = name.strip_prefix("uint") {
            (Kind::UInt, rest)
        } else if let Some(rest) = name.strip_prefix("int") {
            (Kind::Int, rest)
        } else if let Some(rest) = name.strip_prefix("float") {
            (Kind::Float, rest)
        } else if name == "bool" {
            return Some(DType::BOOL);
        } else {
            return None;
        };
        let bits: u8 = rest.parse().ok()?;
        DType::from_dl(
            match kind {
                Kind::Int => DL_INT,
                Kind::UInt => DL_UINT,
                _ => DL_FLOAT,
            },
            bits,
            1,
        )
        .ok()
    }

    /// Bytes of one element.
    pub fn bytes(self) -> usize {
        self.bits as usize / 8
    }

    pub fn is_float(self) -> bool {
        self.kind == Kind::Float
    }
}

fn dl_name(code: u8, bits: u8, lanes: u16) -> String {
    let base = match code {
        DL_INT => format!("int{bits}"),
        DL_UINT if bits == 1 => "bool".to_string(),
        DL_UINT => format!("uint{bits}"),
        DL_FLOAT => format!("float{bits}"),
        DL_BFLOAT => format!("bfloat{bits}"),
        DL_BOOL => "bool".to_string(),
        _ => format!("of DLPack code {code} and {bits} bits"),
    };
    if lanes == 1 { base } else { format!("{base}x{lanes}") }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            Kind::Int => write!(f, "int{}", self.bits),
            Kind::UInt => write!(f, "uint{}", self.bits),
            Kind::Float => write!(f, "float{}", self.bits),
            Kind::Bool => write!(f, "bool"),
        }
    }
}

/// One scalar of a dtype.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    /// A signed integer, sign-extended from its width.
    Int(i64, DType),
    /// An unsigned integer, zero-extended from its width.
    UInt(u64, DType),
    /// A float, already rounded to its width.
    Float(f64, DType),
    Bool(bool),
}

impl Scalar {
    pub fn dtype(self) -> DType {
        match self {
            Scalar::Int(_, t) | Scalar::UInt(_, t) | Scalar::Float(_, t) => t,
            Scalar::Bool(_) => DType::BOOL,
        }
    }

    /// The value as an integer, truncating a float toward zero (Python's `int()`).
    pub fn as_i64(self) -> i64 {
        match self {
            Scalar::Int(v, _) => v,
            Scalar::UInt(v, _) => v as i64,
            Scalar::Float(v, _) => v as i64,
            Scalar::Bool(b) => b as i64,
        }
    }

    pub fn as_f64(self) -> f64 {
        match self {
            Scalar::Int(v, _) => v as f64,
            Scalar::UInt(v, _) => v as f64,
            Scalar::Float(v, _) => v,
            Scalar::Bool(b) => b as i64 as f64,
        }
    }

    fn as_i128(self) -> i128 {
        match self {
            Scalar::Int(v, _) => v as i128,
            Scalar::UInt(v, _) => v as i128,
            Scalar::Float(v, _) => v as i128,
            Scalar::Bool(b) => b as i128,
        }
    }

    /// Python's `bool()` of the value.
    pub fn truthy(self) -> bool {
        match self {
            Scalar::Int(v, _) => v != 0,
            Scalar::UInt(v, _) => v != 0,
            Scalar::Float(v, _) => v != 0.0,
            Scalar::Bool(b) => b,
        }
    }

    /// An integer of `dtype`, wrapped to its width as numpy does.
    pub fn from_i128(v: i128, dtype: DType) -> Scalar {
        match dtype.kind {
            Kind::Int => {
                let shift = 128 - dtype.bits as u32;
                Scalar::Int(((v << shift) >> shift) as i64, dtype)
            }
            Kind::UInt => {
                let mask = if dtype.bits == 64 { u64::MAX } else { (1u64 << dtype.bits) - 1 };
                Scalar::UInt((v as u64) & mask, dtype)
            }
            Kind::Float => Scalar::Float(round_to(v as f64, dtype.bits), dtype),
            Kind::Bool => Scalar::Bool(v != 0),
        }
    }

    pub fn from_f64(v: f64, dtype: DType) -> Scalar {
        match dtype.kind {
            Kind::Float => Scalar::Float(round_to(v, dtype.bits), dtype),
            Kind::Bool => Scalar::Bool(v != 0.0),
            // C conversion, saturating where C leaves it undefined.
            Kind::Int | Kind::UInt => Scalar::from_i128(v as i128, dtype),
        }
    }

    /// numpy's `astype(dtype)`.
    pub fn cast(self, dtype: DType) -> Scalar {
        match self {
            Scalar::Float(v, _) => Scalar::from_f64(v, dtype),
            other if dtype.kind == Kind::Float => Scalar::from_f64(other.as_f64(), dtype),
            other => Scalar::from_i128(other.as_i128(), dtype),
        }
    }

    /// The little-endian bytes of the value.
    pub fn to_bytes(self, out: &mut [u8]) {
        match self {
            Scalar::Int(v, t) => out.copy_from_slice(&v.to_le_bytes()[..t.bytes()]),
            Scalar::UInt(v, t) => out.copy_from_slice(&v.to_le_bytes()[..t.bytes()]),
            Scalar::Bool(b) => out[0] = b as u8,
            Scalar::Float(v, t) => match t.bits {
                16 => out.copy_from_slice(&f32_to_f16(v as f32).to_le_bytes()),
                32 => out.copy_from_slice(&(v as f32).to_le_bytes()),
                _ => out.copy_from_slice(&v.to_le_bytes()),
            },
        }
    }

    /// The value of `dtype` held in little-endian `bytes`.
    pub fn from_bytes(bytes: &[u8], dtype: DType) -> Scalar {
        let mut word = [0u8; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        let raw = u64::from_le_bytes(word);
        match dtype.kind {
            Kind::Int => Scalar::from_i128(raw as i128, dtype),
            Kind::UInt => Scalar::UInt(raw, dtype),
            Kind::Bool => Scalar::Bool(raw & 0xff != 0),
            Kind::Float => Scalar::Float(
                match dtype.bits {
                    16 => f16_to_f32(raw as u16) as f64,
                    32 => f32::from_bits(raw as u32) as f64,
                    _ => f64::from_bits(raw),
                },
                dtype,
            ),
        }
    }
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scalar::Int(v, _) => write!(f, "{v}"),
            Scalar::UInt(v, _) => write!(f, "{v}"),
            Scalar::Float(v, _) => write!(f, "{v}"),
            Scalar::Bool(b) => write!(f, "{}", if *b { "True" } else { "False" }),
        }
    }
}

/// Round `v` to a float of `bits` bits, keeping it in an `f64`.
pub fn round_to(v: f64, bits: u8) -> f64 {
    match bits {
        16 => f16_to_f32(f32_to_f16(v as f32)) as f64,
        32 => v as f32 as f64,
        _ => v,
    }
}

/// IEEE binary16 bits of `x`, rounded to nearest even.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        // Inf or NaN; keep NaN quiet.
        return sign | 0x7c00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal or zero in half precision.
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let rounded = if rem > mid || (rem == mid && half & 1 == 1) { half + 1 } else { half };
        return sign | rounded as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) { half + 1 } else { half };
    // A carry into the exponent is the correct result, up to infinity.
    sign | rounded as u16
}

/// The `f32` value of IEEE binary16 bits.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal: man * 2^-24, exact in f32.
            let v = man as f32 * 2f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// A binary operator of the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Min,
    Max,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    /// Truncating division of integers (`Div`), true division of floats.
    Div,
    /// The remainder of truncating division (`Mod`); `fmod`-like for floats.
    Mod,
    FloorDiv,
    FloorMod,
}

/// Why a binary operation cannot be computed.
pub enum ArithError {
    DivisionByZero,
    Unsupported(String),
}

/// numpy's `op(a, b)` followed by `astype(out)`, as `interp.py` computes it.
pub fn binary(op: BinOp, a: Scalar, b: Scalar, out: DType) -> Result<Scalar, ArithError> {
    use BinOp::*;
    let float = a.dtype().is_float() || b.dtype().is_float();
    let cmp = |r: bool| Ok(Scalar::Bool(r).cast(out));
    if float {
        // Arithmetic in the operands' own precision: numpy computes float32 with float32.
        let prec = a.dtype().bits.max(b.dtype().bits);
        let prec = if a.dtype().is_float() && b.dtype().is_float() {
            prec
        } else if a.dtype().is_float() {
            a.dtype().bits
        } else {
            b.dtype().bits
        };
        let (x, y) = (a.as_f64(), b.as_f64());
        let r = |v: f64| round_to(v, prec);
        let v = match op {
            Add => r(x + y),
            Sub => r(x - y),
            Mul => r(x * y),
            Div => r(x / y),
            Min => {
                if x.is_nan() || y.is_nan() {
                    f64::NAN
                } else {
                    x.min(y)
                }
            }
            Max => {
                if x.is_nan() || y.is_nan() {
                    f64::NAN
                } else {
                    x.max(y)
                }
            }
            Eq => return cmp(x == y),
            Ne => return cmp(x != y),
            Lt => return cmp(x < y),
            Le => return cmp(x <= y),
            Gt => return cmp(x > y),
            Ge => return cmp(x >= y),
            FloorDiv => r(npy_divmod(x, y).0),
            FloorMod => r(npy_divmod(x, y).1),
            Mod => r(npy_divmod(x, y).1),
            BitAnd | BitOr | BitXor | Shl | Shr => {
                return Err(ArithError::Unsupported(format!("{op:?} of floats")));
            }
        };
        return Ok(Scalar::from_f64(v, out));
    }
    let bits = a.dtype().bits.max(b.dtype().bits) as u32;
    let signed = matches!(a, Scalar::Int(..)) || matches!(b, Scalar::Int(..));
    let (x, y) = (a.as_i128(), b.as_i128());
    let v: i128 = match op {
        Add => x.wrapping_add(y),
        Sub => x.wrapping_sub(y),
        Mul => x.wrapping_mul(y),
        Min => x.min(y),
        Max => x.max(y),
        Eq => return cmp(x == y),
        Ne => return cmp(x != y),
        Lt => return cmp(x < y),
        Le => return cmp(x <= y),
        Gt => return cmp(x > y),
        Ge => return cmp(x >= y),
        BitAnd => x & y,
        BitOr => x | y,
        BitXor => x ^ y,
        // numpy defines shifts past the width: zeros, or the sign for a signed right shift.
        Shl => {
            if y < 0 || y >= bits as i128 {
                0
            } else {
                x << y
            }
        }
        Shr => {
            if y < 0 || y >= bits as i128 {
                if signed && x < 0 { -1 } else { 0 }
            } else {
                x >> y
            }
        }
        Div | Mod | FloorDiv | FloorMod => {
            if y == 0 {
                return Err(ArithError::DivisionByZero);
            }
            // The Python interpreter divides in int64.
            let (x, y) = (x as i64 as i128, y as i64 as i128);
            match op {
                Div => x / y,
                Mod => x % y,
                FloorDiv => {
                    let q = x / y;
                    if x % y != 0 && ((x < 0) != (y < 0)) { q - 1 } else { q }
                }
                _ => {
                    let m = x % y;
                    if m != 0 && ((m < 0) != (y < 0)) { m + y } else { m }
                }
            }
        }
    };
    Ok(Scalar::from_i128(v, out))
}

/// numpy's `npy_divmod`: Python's floor division and modulo of floats.
fn npy_divmod(a: f64, b: f64) -> (f64, f64) {
    if b == 0.0 {
        let m = a % b; // NaN
        return (a / b, m);
    }
    let mut m = a % b;
    let mut div = (a - m) / b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m += b;
            div -= 1.0;
        }
    } else {
        m = 0f64.copysign(b);
    }
    let floordiv = if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 {
            f += 1.0;
        }
        f
    } else {
        0f64.copysign(a / b)
    };
    (floordiv, m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_round_trip() {
        for h in 0u16..=0xffff {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "{h:#x}");
        }
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00); // tie to even
    }

    #[test]
    fn integer_wrap_and_divide() {
        let i32_ = DType { kind: Kind::Int, bits: 32 };
        let a = Scalar::Int(i32::MAX as i64, i32_);
        let one = Scalar::Int(1, i32_);
        assert!(
            matches!(binary(BinOp::Add, a, one, i32_), Ok(Scalar::Int(v, _)) if v == i32::MIN as i64)
        );
        let m7 = Scalar::Int(-7, i32_);
        let two = Scalar::Int(2, i32_);
        assert!(matches!(binary(BinOp::FloorDiv, m7, two, i32_), Ok(Scalar::Int(-4, _))));
        assert!(matches!(binary(BinOp::FloorMod, m7, two, i32_), Ok(Scalar::Int(1, _))));
        assert!(matches!(binary(BinOp::Div, m7, two, i32_), Ok(Scalar::Int(-3, _))));
        assert!(matches!(binary(BinOp::Mod, m7, two, i32_), Ok(Scalar::Int(-1, _))));
    }
}
