# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Agent-oriented Hexagon assembly inspector (stack depth, hardware loops, spills, HMX ops).

Parses ``hexagon-llvm-objdump -d --no-show-raw-insn`` output into structured
per-function and per-hardware-loop (``loop0`` / ``loop1``) statistics so an
agent can inspect packet counts, literal ``vmem(r29...)`` spills/reloads,
non-stack scalar ``memw`` loads, stack frames, and HMX instruction counts in
one command::

    python -m tvm_tirx.backend.hexagon.inspect_asm kernel.o --symbol my_kernel --json

Pure Python stdlib: works standalone without importing compiled TVM extensions.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

_FUNC_HDR_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
_INSN_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+(.*)$")
_ALLOCFRAME_RE = re.compile(r"\ballocframe\((?:r29\s*,\s*)?#(0x[0-9a-fA-F]+|\d+)\)")
_LOOP_RE = re.compile(
    r"\b(loop[01])\(\s*(0x[0-9a-fA-F]+|[0-9a-fA-F]+)(?:\s*<[^>]*>)?\s*,\s*([^)\s]+)\s*\)"
)
_STACK_VMEM_STORE_RE = re.compile(r"\bvmemu?\(\s*r29\b[^)]*\)(?::[a-z]+)?\s*=")
_STACK_VMEM_LOAD_RE = re.compile(r"=\s*vmemu?\(\s*r29\b")
_STACK_SCALAR_LOAD_RE = re.compile(r"=\s*mem(?:u?[bhw]|d)\(\s*r29\b")
_NON_STACK_SCALAR_LOAD_RE = re.compile(r"=\s*mem(?:u?[bhw]|d)\(\s*(?!r29\b|r30\b)[a-zA-Z0-9_]+")
_HMX_INSN_RE = re.compile(
    r"\b(?:mxclracc(?:\.hf)?|bias\s*=\s*mxmem2|"
    r"activation\.(?:hf|ub|b|h)\s*=\s*mxmem|weight\.(?:hf|ub|b|h)\s*=\s*mxmem|"
    r"cvt\.(?:ub|uh|hf)\s*=\s*acc|mxmem\([^)]*\)(?::[a-z0-9.]+)*\s*=\s*(?:acc|cvt))\b"
)
_HVX_INSN_RE = re.compile(r"\bv\d+(?::\d+)?(?:\.[a-z0-9]+)?\b|\bq[0-3]\b|\bvmemu?\(")
_CALL_RE = re.compile(r"\bcallr?\b")


@dataclass(frozen=True)
class Packet:
    """One decoded Hexagon VLIW instruction packet."""

    addr: int
    end_addr: int
    text: str
    endloop0: bool = False
    endloop1: bool = False


@dataclass(frozen=True)
class LoopReport:
    """Static instruction/memory summary of one Hexagon hardware loop."""

    kind: str  # "loop0" or "loop1"
    start_addr: str
    end_addr: str
    trip_count: int | str
    packets: int
    stack_vmem_stores: int
    stack_vmem_loads: int
    stack_scalar_loads: int
    non_stack_scalar_loads: int
    hvx_insns: int
    hmx_insns: int
    has_calls: bool
    nested_loop0: bool


@dataclass(frozen=True)
class FunctionReport:
    """Static summary of one disassembled Hexagon function."""

    name: str
    stack_frame_bytes: int
    total_packets: int
    hvx_insns: int
    hmx_insns: int
    stack_vmem_stores: int
    stack_vmem_loads: int
    loops: list[LoopReport] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_int(token: str) -> int:
    return int(token, 16) if token.lower().startswith("0x") else int(token, 10)


def _parse_trip_count(token: str) -> int | str:
    t = token.strip()
    if t.startswith("#"):
        try:
            return _parse_int(t[1:])
        except ValueError:
            return t
    return t


def _parse_packets(lines: list[tuple[int | None, str]]) -> list[Packet]:
    packets: list[Packet] = []
    cur_start: int | None = None
    cur_end: int = 0
    cur_parts: list[str] = []

    for addr, body in lines:
        s = body.strip()
        if not s:
            continue
        if cur_start is None:
            if addr is None:
                continue
            if "{" in s:
                cur_start = addr
                cur_end = addr
                cur_parts = [s]
                if "}" in s:
                    joined = "\n".join(cur_parts)
                    packets.append(
                        Packet(
                            addr=cur_start,
                            end_addr=cur_end,
                            text=joined,
                            endloop0=":endloop0" in joined,
                            endloop1=":endloop1" in joined or ":endloop01" in joined,
                        )
                    )
                    cur_start = None
                    cur_parts = []
            else:
                packets.append(
                    Packet(
                        addr=addr,
                        end_addr=addr,
                        text=s,
                        endloop0=":endloop0" in s,
                        endloop1=":endloop1" in s or ":endloop01" in s,
                    )
                )
        else:
            if addr is not None:
                cur_end = addr
            cur_parts.append(s)
            if "}" in s:
                joined = "\n".join(cur_parts)
                packets.append(
                    Packet(
                        addr=cur_start,
                        end_addr=cur_end,
                        text=joined,
                        endloop0=":endloop0" in joined,
                        endloop1=":endloop1" in joined or ":endloop01" in joined,
                    )
                )
                cur_start = None
                cur_parts = []

    if cur_start is not None and cur_parts:
        joined = "\n".join(cur_parts)
        packets.append(
            Packet(
                addr=cur_start,
                end_addr=cur_end,
                text=joined,
                endloop0=":endloop0" in joined,
                endloop1=":endloop1" in joined or ":endloop01" in joined,
            )
        )
    return packets


def _count_packet_metrics(pkts: list[Packet]) -> tuple[int, int, int, int, int, int, bool]:
    sv_st = sv_ld = ss_ld = ns_ld = hvx_n = hmx_n = 0
    has_calls = False
    for pkt in pkts:
        for line in pkt.text.splitlines():
            clean = line.replace("{", " ").replace("}", " ")
            sv_st += len(_STACK_VMEM_STORE_RE.findall(clean))
            sv_ld += len(_STACK_VMEM_LOAD_RE.findall(clean))
            ss_ld += len(_STACK_SCALAR_LOAD_RE.findall(clean))
            ns_ld += len(_NON_STACK_SCALAR_LOAD_RE.findall(clean))
            if _HMX_INSN_RE.search(clean):
                hmx_n += 1
            elif _HVX_INSN_RE.search(clean):
                hvx_n += 1
            if _CALL_RE.search(clean):
                has_calls = True
    return sv_st, sv_ld, ss_ld, ns_ld, hvx_n, hmx_n, has_calls


def _analyze_function(name: str, lines: list[tuple[int | None, str]]) -> FunctionReport:
    packets = _parse_packets(lines)
    stack_frame = 0
    for pkt in packets:
        m = _ALLOCFRAME_RE.search(pkt.text)
        if m:
            stack_frame = max(stack_frame, _parse_int(m.group(1)))

    sv_st, sv_ld, _, _, hvx_n, hmx_n, _ = _count_packet_metrics(packets)
    addr_to_idx = {pkt.addr: i for i, pkt in enumerate(packets)}
    loops: list[LoopReport] = []
    seen_loops: set[tuple[str, int, int]] = set()

    for pkt in packets:
        for m in _LOOP_RE.finditer(pkt.text):
            kind = m.group(1)
            target_addr = int(m.group(2), 16)
            trip = _parse_trip_count(m.group(3))
            start_idx = addr_to_idx.get(target_addr)
            if start_idx is None:
                continue
            end_idx = None
            for j in range(start_idx, len(packets)):
                if (kind == "loop0" and packets[j].endloop0) or (
                    kind == "loop1" and packets[j].endloop1
                ):
                    end_idx = j
                    break
            if end_idx is None:
                continue
            key = (kind, packets[start_idx].addr, packets[end_idx].addr)
            if key in seen_loops:
                continue
            seen_loops.add(key)
            body = packets[start_idx : end_idx + 1]
            l_st, l_ld, l_ss, l_ns, l_hvx, l_hmx, l_calls = _count_packet_metrics(body)
            nested = kind == "loop1" and any(p.endloop0 for p in body)
            loops.append(
                LoopReport(
                    kind=kind,
                    start_addr=f"0x{packets[start_idx].addr:x}",
                    end_addr=f"0x{packets[end_idx].addr:x}",
                    trip_count=trip,
                    packets=len(body),
                    stack_vmem_stores=l_st,
                    stack_vmem_loads=l_ld,
                    stack_scalar_loads=l_ss,
                    non_stack_scalar_loads=l_ns,
                    hvx_insns=l_hvx,
                    hmx_insns=l_hmx,
                    has_calls=l_calls,
                    nested_loop0=nested,
                )
            )

    return FunctionReport(
        name=name,
        stack_frame_bytes=stack_frame,
        total_packets=len(packets),
        hvx_insns=hvx_n,
        hmx_insns=hmx_n,
        stack_vmem_stores=sv_st,
        stack_vmem_loads=sv_ld,
        loops=loops,
    )


def analyze_disassembly(
    text: str,
    *,
    symbols: list[str] | tuple[str, ...] | None = None,
    symbol_regex: str | None = None,
) -> list[FunctionReport]:
    """Parse ``llvm-objdump -d --no-show-raw-insn`` output into :class:`FunctionReport`s."""
    pattern = re.compile(symbol_regex) if symbol_regex else None
    sym_set = set(symbols) if symbols else None
    reports: list[FunctionReport] = []
    cur_name: str | None = None
    cur_lines: list[tuple[int | None, str]] = []

    def flush():
        nonlocal cur_name, cur_lines
        if cur_name is None:
            return
        keep = True
        if sym_set is not None and cur_name not in sym_set:
            keep = False
        if pattern is not None and not pattern.search(cur_name):
            keep = False
        if keep:
            reports.append(_analyze_function(cur_name, cur_lines))
        cur_name = None
        cur_lines = []

    for line in text.splitlines():
        hdr = _FUNC_HDR_RE.match(line)
        if hdr:
            flush()
            cur_name = hdr.group(1)
            continue
        if cur_name is not None:
            m = _INSN_LINE_RE.match(line)
            if m:
                cur_lines.append((int(m.group(1), 16), m.group(2)))
            elif line.strip() and line[0].isspace():
                cur_lines.append((None, line.strip()))
    flush()
    return reports


def find_objdump(objdump: str | os.PathLike | None = None) -> str:
    """Locate ``hexagon-llvm-objdump`` (preferred) or ``llvm-objdump``."""
    if objdump is not None:
        return str(objdump)
    env_cc = os.environ.get("HEXAGON_CLANG")
    if env_cc:
        for name in ("hexagon-llvm-objdump", "llvm-objdump"):
            cand = Path(env_cc).with_name(name)
            if cand.is_file():
                return str(cand)
    for env_root in ("HEXAGON_TOOLCHAIN", "HEXAGON_TOOLS_ROOT", "DEFAULT_HEXAGON_TOOLS_ROOT"):
        tc = os.environ.get(env_root)
        if tc:
            for name in ("hexagon-llvm-objdump", "llvm-objdump"):
                cand = Path(tc) / "bin" / name
                if cand.is_file():
                    return str(cand)
    for name in ("hexagon-llvm-objdump", "llvm-objdump"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError(
        "hexagon-llvm-objdump / llvm-objdump not found; pass objdump=... or set HEXAGON_CLANG"
    )


def inspect_object(
    obj_path: str | os.PathLike,
    *,
    symbols: list[str] | tuple[str, ...] | None = None,
    symbol_regex: str | None = None,
    mcpu: str = "hexagonv79",
    mattr: str | None = "+hmx",
    objdump: str | os.PathLike | None = None,
) -> list[FunctionReport]:
    """Disassemble ``obj_path`` and return structured per-function / per-loop reports."""
    tool = find_objdump(objdump)
    cmd = [tool, "-d", "--no-show-raw-insn", f"--mcpu={mcpu}"]
    if mattr:
        cmd.append(f"--mattr={mattr}")
    cmd.append(str(obj_path))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and mattr == "+hmx":
        # Upstream llvm-objdump without Qualcomm's HMX subtarget feature: retry without --mattr.
        proc = subprocess.run(
            [tool, "-d", "--no-show-raw-insn", f"--mcpu={mcpu}", str(obj_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"{tool} failed (rc={proc.returncode}):\n{proc.stderr}")
    return analyze_disassembly(proc.stdout, symbols=symbols, symbol_regex=symbol_regex)


def format_report(reports: list[FunctionReport]) -> str:
    """Format function and loop reports as a concise Markdown summary."""
    lines: list[str] = []
    for fn in reports:
        lines.append(
            f"### {fn.name} "
            f"(stack={fn.stack_frame_bytes} B, packets={fn.total_packets}, "
            f"hvx={fn.hvx_insns}, hmx={fn.hmx_insns}, "
            f"vmem(r29) st/ld={fn.stack_vmem_stores}/{fn.stack_vmem_loads})"
        )
        if not fn.loops:
            lines.append("  (no hardware loops)")
            continue
        lines.append(
            "| loop | range | trip | pkts | vmem(r29) st/ld | stack memw | non-stack memw | hmx |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for lp in fn.loops:
            lines.append(
                f"| {lp.kind} | {lp.start_addr}..{lp.end_addr} | {lp.trip_count} | "
                f"{lp.packets} | {lp.stack_vmem_stores}/{lp.stack_vmem_loads} | "
                f"{lp.stack_scalar_loads} | {lp.non_stack_scalar_loads} | {lp.hmx_insns} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect Hexagon object disassembly for loops.")
    parser.add_argument("path", help="Path to Hexagon ELF .o / .so (or '-' / .s with --text)")
    parser.add_argument("--symbol", action="append", help="Exact symbol name to include")
    parser.add_argument("--regex", help="Regex filter on symbol names")
    parser.add_argument("--mcpu", default="hexagonv79", help="Target Hexagon CPU (default v79)")
    parser.add_argument(
        "--mattr",
        default="+hmx",
        help="Subtarget attributes for objdump (default '+hmx'; pass '' to disable)",
    )
    parser.add_argument("--objdump", help="Path to hexagon-llvm-objdump / llvm-objdump")
    parser.add_argument("--text", action="store_true", help="Read raw objdump text instead of ELF")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args(argv)

    if args.text:
        raw = sys.stdin.read() if args.path == "-" else Path(args.path).read_text()
        reports = analyze_disassembly(raw, symbols=args.symbol, symbol_regex=args.regex)
    else:
        reports = inspect_object(
            args.path,
            symbols=args.symbol,
            symbol_regex=args.regex,
            mcpu=args.mcpu,
            mattr=args.mattr or None,
            objdump=args.objdump,
        )
    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        print(format_report(reports))
    return 0


__all__ = [
    "FunctionReport",
    "LoopReport",
    "Packet",
    "analyze_disassembly",
    "find_objdump",
    "format_report",
    "inspect_object",
]

if __name__ == "__main__":
    raise SystemExit(main())
