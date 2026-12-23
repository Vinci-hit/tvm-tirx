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

# MUL_MAT on the phone: TIRx vs native HTP

Instructions for the AI that runs the device side (SM8750, `-b HTP0` only).
Goal: first prove, shape by shape, that the TIRx kernel is the one that runs
(clean / poison / fallback), then the TIRx/native time ratio at decode and
prefill. Rules as in [DEVICE_TEST.md](DEVICE_TEST.md) and
[FA_PREFILL_DEVICE_TEST.md](FA_PREFILL_DEVICE_TEST.md): correctness before
perf, host lib and skel rebuilt and deployed as a pair, stop the device's
background stack after the run. Measure only; do not change the kernel.

(The rest is in Chinese, as handed to the device-side AI.)

---

## 0.1 2026-12-23 更新：改用 SDK C 后端（`backend="c"`）做 SM8750 基线实测

Priority 1（`FLASH_ATTN_EXT` prefill）已在 `bd7d30f15`（R25）结项，现在启动 Priority 2（`MUL_MAT`）。

- **编译后端切换为 `backend="c"`**：`matmul.make_hmx_kernel` 已通过 `test_codegen_c.py` 全部 3 种权重类型（`f16`/`q4_0`/`q8_0`）及 SDK `hexagon-clang` 编译测试。本轮直接用 `linker.export_objects(mm_kernels, out_dir, target="qcom/sm8750", backend="c")` 将 9 个静态内核一次导出为单个 `.o`（无需 LLVM 23、无需逐内核核对 SHA-256 哈希，只需确认导出成功、`nm` 包含全部 9 个 `__tvm_ffi_tirx_mm_*` 符号且链接无未解析 `tirx_` 符号）。
- **验证门禁保持不变**：9 个形状必须先全部通过 **clean（对照 CPU） + 毒值（`-DTIRX_MM_POISON` 预期 FAIL） + 回退（`n=7` OK 且无命中打印）**，再对通过的形状测 3 轮中位数 perf（TIRx vs 原版 `MM_SELECT=3` 默认路径，以及 `q4_0`/`q8_0` 在 `n=8, 512` 下对比原版 `MM_SELECT=2` fp16 HMX 路径）。
- **本轮只测基线、不改内核**：先核实 #24 的 576B/1088B `q4_0`/`q8_0` 重排格式与 `f16` `HTP_TENSOR_TILED` 在真机上的正确性，并摸清各档位（`n=1, 8, 512`）相对 `MM_SELECT=3` 和 `MM_SELECT=2` 的精确差距，作为下一轮动态 `m` / decode HVX / W8A8 int8 HMX 的优化依据。

## 0. 为什么要这一轮（2026-12-21）

- 12 月 15 日那组 MUL_MAT 数（Q4_0 prefill 1.002×、decode 1.012×）**作废**。同一天 FA 也是 0.998×，后来 TIRx 的 FA 真跑起来是原版的 2–5 倍慢。几个比值全挤在 1.00 附近，最可能是形状门没匹配上，回退到了原版。所以这一轮每个形状都要先证明走的是 TIRx，再谈性能。
- Q4_0 / Q8_0 的 NaN（12 月 14 日）由 #24 修了：llama.cpp 重排后，DDR 里的 tile 按 576 / 1088 字节紧挨着放。这个修复还没上机复验。
- 本轮不改内核代码，用 main（含 #42 的 `bab0ddf` 或更新）。本文档之外没有代码改动。
- 和 FA 文档的 0.18 节共用一次重建：C++ 和 skel 照 0.18 节第 1 步重编一次就够了。

**原版怎么选路**（读 llama.cpp `4fd791031` 的 `htp-kparams.cpp`、`htp/matmul-ops.h` 得到的，不是实测）：

- 环境变量 `GGML_HEXAGON_MM_SELECT`：
  - `3`（默认）：W8A8 int8 HMX → fp16 HMX → HVX。
  - `2`：fp16 HMX → HVX。
  - `1`：只用 HVX。
- token 数 `n <= 4`（`HTP_MM_HMX_MIN_NROWS`）不走 HMX，走 HVX。所以 `n=1` 原版是 HVX，`n=8` 和 `n=512` 是 HMX。
- Q4_0 / Q8_0 在 `MM_SELECT=3` 时走 W8A8：权重 tile 转成 int8，激活也量化成 int8，用 int8 HMX。f16 权重只有 fp16 HMX 这一条。

**TIRx 这边**：不管 `n` 是多少都走 HMX（行补到 32）。Q4_0 / Q8_0 是先用 HVX 反量化成 fp16 tile，再用 fp16 HMX。

所以量化权重要和原版比两次：
- 原版默认（`MM_SELECT=3`）：这是用户实际拿到的速度。
- 原版 fp16 HMX（`MM_SELECT=2`）：和 TIRx 是同一种算法，比的是代码质量。

## 1. 形状（`make_test_cases_perf()` 里的 `test_mul_mat(type_a, F32, 4096, n, 14336)`）

一共 9 个：`type_a` 取 f16 / q4_0 / q8_0，`n` 取 1 / 8 / 512。

ggml 的记法是：`m=4096` 个输出，`n` 个 token，`k=14336`。内核参数的顺序是（token 数，输出数，k）。

| 键（导出符号） | type_a | n | `-p` 正则 | op_flops |
| --- | --- | --- | --- | --- |
| `tirx_mm_f16_n1` | f16 | 1 | `type_a=f16,type_b=f32,m=4096,n=1,k=14336,` | 117.44 MFLOP |
| `tirx_mm_f16_n8` | f16 | 8 | `type_a=f16,type_b=f32,m=4096,n=8,k=14336,` | 939.52 MFLOP |
| `tirx_mm_f16_n512` | f16 | 512 | `type_a=f16,type_b=f32,m=4096,n=512,k=14336,` | 60.13 GFLOP |
| `tirx_mm_q4_0_n1` | q4_0 | 1 | `type_a=q4_0,type_b=f32,m=4096,n=1,k=14336,` | 117.44 MFLOP |
| `tirx_mm_q4_0_n8` | q4_0 | 8 | `type_a=q4_0,type_b=f32,m=4096,n=8,k=14336,` | 939.52 MFLOP |
| `tirx_mm_q4_0_n512` | q4_0 | 512 | `type_a=q4_0,type_b=f32,m=4096,n=512,k=14336,` | 60.13 GFLOP |
| `tirx_mm_q8_0_n1` | q8_0 | 1 | `type_a=q8_0,type_b=f32,m=4096,n=1,k=14336,` | 117.44 MFLOP |
| `tirx_mm_q8_0_n8` | q8_0 | 8 | `type_a=q8_0,type_b=f32,m=4096,n=8,k=14336,` | 939.52 MFLOP |
| `tirx_mm_q8_0_n512` | q8_0 | 512 | `type_a=q8_0,type_b=f32,m=4096,n=512,k=14336,` | 60.13 GFLOP |

`op_flops` 是 `2*m*n*k`，两边口径一样。

## 2. 编内核，并且编完立刻核对

**先跑门禁**。括号里是云端的结果：
- FA 文档 0.18 节第 2 步的门禁。
- `python -m pytest tests/python/backend/hexagon/lite/test_kernels.py -k matmul`（46 passed，约 15 秒）
- `python -m pytest tests/python/backend/hexagon/test_quant.py`（4 passed）
- `python -m pytest tests/python/backend/hexagon/lite/test_perf_shapes.py -k "MUL_MAT and 14336"`（28 passed）

**再编内核**。这 9 个内核和 FA 0.18 节的变体 A 放进同一套 `.o` 和 skel。FA 的模块开关不影响矩阵乘，所以测变体 A 的时候顺手把这里也测了。如果 0.18 节已经跑完，就在默认的 57 个上加这 9 个，单独编一套。

本地 `generate_kernels.py` 里可能已经有矩阵乘的内核，键名不知道，所以先打印出来，带回来。**接线只调下面这 9 个键。** 旧的矩阵乘接线要删掉，不然旧的形状门可能先匹配上。

```python
import hashlib
import importlib.util
import os
import tempfile

import tvm_tirx
import tvm_tirx.backend.hexagon.linker as linker
from tvm_tirx.backend.hexagon.kernels import matmul

GEN = "<本地 generate_kernels.py 的路径>"
spec = importlib.util.spec_from_file_location("generate_kernels", GEN)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
kernels = gen.make_kernels(workers=6)  # 和 FA 变体 A 同编时：在替换完 4 个 FA 之后接着往下走
print("原有内核数", len(kernels))
print("原有的矩阵乘键", sorted(k for k in kernels if any(s in k for s in ("mm", "mul_mat", "matmul"))))

target = dict(tvm_tirx.target.Target("qcom/sm8750").export())
target["llvm-options"] = ["-verify-machineinstrs"]

for w in ("f16", "q4_0", "q8_0"):
    for n in (1, 8, 512):
        key = f"tirx_mm_{w}_n{n}"
        k = matmul.make_hmx_kernel(n, 4096, 14336, weights=w, workers=6)
        print(key, matmul.hmx_layout(n, 4096, 14336, weights=w))
        print(key, next(s.strip() for s in k.func.script().splitlines() if s.strip().startswith("def ")))
        for p in linker.export_objects({key: k}, tempfile.mkdtemp(), target=target):  # 单独编一次，对哈希
            b = open(p, "rb").read()
            print(key, os.path.basename(p), len(b), hashlib.sha256(b).hexdigest())
        kernels[key] = k
print("内核数", len(kernels))
print(linker.export_objects(kernels, "out/mm", target=target))
```

**必须看到**：

1. 签名：`def matmul_hmx(Wt: T.Tensor((57344, W), ...), X: T.Tensor((n, 14336), T.float32), Y: T.Tensor((n, 4096), T.float32))`。`Wt` 的列数 W：f16 是 `1024`（`T.float16`），q4_0 是 `576`，q8_0 是 `1088`（都是 `T.uint8`）。q4_0 / q8_0 如果打印出 640 / 1152，说明用的是 #24 之前的代码。
2. 布局和 VTCM（预算 8,388,480 字节）：

   | 形状 | `m_tiles` | `nc` | `blocks` | VTCM 字节 |
   | --- | --- | --- | --- | --- |
   | f16 n=1、n=8 | 1 | 2 | 1 | 6,723,584 |
   | f16 n=512 | 4 | 1 | 4 | 6,756,352 |
   | q4_0 n=1、n=8 | 1 | 2 | 1 | 6,608,896 |
   | q4_0 n=512 | 4 | 1 | 4 | 6,699,008 |
   | q8_0 n=1、n=8 | 1 | 2 | 1 | 7,985,152 |
   | q8_0 n=512 | 4 | 1 | 4 | 7,387,136 |

3. 单独编的哈希。每个键都编出两个 `.o`，`tirx_1.o` 全是 1,280 字节 `274eadbb…cc24f01f`。`tirx_0.o` 如下（云端 main `bab0ddf`，LLVM 23.1.x，带 `-verify-machineinstrs`；FA 那次已经核对过，云端和本地编出来逐字节相同）：

   | 键 | `tirx_0.o` 字节 | SHA-256 |
   | --- | --- | --- |
   | `tirx_mm_f16_n1` | 19,780 | `b83d395f…91e0db52` |
   | `tirx_mm_f16_n8` | 19,784 | `94919e8e…6f69997e` |
   | `tirx_mm_f16_n512` | 17,768 | `dc61c11d…eb14007d` |
   | `tirx_mm_q4_0_n1` | 20,868 | `5fc8f00f…a07c4afa` |
   | `tirx_mm_q4_0_n8` | 20,872 | `97e01272…0443e55b` |
   | `tirx_mm_q4_0_n512` | 19,016 | `332583eb…c1924866` |
   | `tirx_mm_q8_0_n1` | 20,552 | `82b221aa…7db2a9d4` |
   | `tirx_mm_q8_0_n8` | 20,520 | `531bdf21…54711007` |
   | `tirx_mm_q8_0_n512` | 18,696 | `a6027351…c6dff7c3` |

4. 最后打印出整套 `.o` 的路径，进程没有中止。打印了 `*** Bad machine code` 就停下。

云端另外查过：9 个内核按 `test_qf_spills.py` 的计法都是 0 个 qf spill（向量 spill 一共 2–6 个，都不是 qf 值）。

哈希不对就停下，别上机。先查 tvm-tirx 的版本和本地改动，把差异带回来。

## 3. 接线（全部满足才走 TIRx，否则回退原版）

只改 DSP 侧矩阵乘的入口，用一张 9 行的表做形状门：

- `dst->op == MUL_MAT`（不是 `MUL_MAT_ID`），没有融合的 bias / add / GLU。
- `src0`（权重）：`type` 是 f16 / q4_0 / q8_0，`ne={14336, 4096, 1, 1}`。必须带 `HTP_TENSOR_TILED` 标志（主机的 runtime repack 默认会给权重打这个标志），也就是 llama.cpp 重排后的 tile 布局。字节数：f16 117,440,512，q4_0 33,030,144，q8_0 62,390,272。
- `src1`（激活）：f32，`ne={14336, n, 1, 1}`，连续，`nb[1]=14336*4`。
- `dst`：f32，`ne={4096, n, 1, 1}`，连续。
- `n` 是 1、8、512 之一，`type` 对得上表里的键。

传给内核的 DLTensor（静态形状，`byte_offset=0`），参数顺序是 `(Wt, X, Y)`：

| 参数 | shape | dtype | data |
| --- | --- | --- | --- |
| Wt | f16：`{57344, 1024}`；q4_0：`{57344, 576}`；q8_0：`{57344, 1088}` | f16：`float16`；量化：`uint8` | `src0->data` |
| X | `{n, 14336}` | `float32` | `src1->data` |
| Y | `{n, 4096}` | `float32` | `dst->data` |

**命中打印**：在 TIRx 分支里调用内核之前，每个键第一次命中时用 FARF 打一行，比如 `tirx-mm hit tirx_mm_q4_0_n512`（每个键一个 static 标志，只打一次）。

- clean 和 perf 的日志里都必须看到这一行。perf 日志里没有它，那次 perf 数作废。
- 回退用例里不能出现这一行。
- FARF 看不到的话，照 FA 轮次的做法打开 `test-backend-ops.farf`。

**原版选路打印**：在 `htp-kparams.cpp` 的 `htp_kparams_solve_matmul_impl` 里，`finalize:` 那段的 `return true` 之前加一行：

```cpp
GGML_LOG_INFO("mm-kparams ne11=%d wtype=%d kernel_type=%d vtcm=%d\n", ne11, (int) wtype, (int) kparams->kernel_type, (int) kparams->vtcm_size);
```

`kernel_type` 的值：1 = HMX_F16_2D，3 = HMX_W8A8_2D，5 = HVX_F16_F16_VTCM，8 = HVX_QUANT_ROW，9 = HVX_QUANT_BLOCK。主机不知道有 TIRx，所以 TIRx 跑的时候这行也会打，照记即可。

## 4. 正确性

把下面这些加进 `make_test_cases_eval()`。最后一行是回退用例：`n=7` 不在表里。

```cpp
for (ggml_type t : {GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
    for (int n : {1, 8, 512}) {
        test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 4096, n, 14336, {1, 1}, {1, 1}));
    }
    test_cases.emplace_back(new test_mul_mat(t, GGML_TYPE_F32, 4096, 7, 14336, {1, 1}, {1, 1}));
}
```

对 9 个形状每个做三项：

1. clean：`test-backend-ops test -b HTP0 -o MUL_MAT -p '<正则>'` 应该 OK（MUL_MAT 的 NMSE 门槛是 5e-4），并且日志里有命中打印。
2. 毒值：在 TIRx 分支里、内核返回之后，把 `((float *) dst->data)[0]` 写成 NaN，应该 FAIL。毒值靠编译宏打开，比如 `-DTIRX_MM_POISON`。换宏以后要删掉 skel 的构建目录重新配置，原因见 FA 文档第 4 节（旧缓存会盖过新的 `CMAKE_C_FLAGS`；新目录要加 `-G Ninja`）。
3. 回退：每种 type 跑一次 `n=7`（正则把 `n=1,` 换成 `n=7,`），应该 OK，并且没有命中打印。

clean FAIL 的话，只记录，不改内核：
- 带回 NMSE，以及前 8 个输出（TIRx 和 CPU 各一份）。
- 如果 q4_0 / q8_0 OK 而 f16 FAIL，先查 f16 权重有没有带 `HTP_TENSOR_TILED`，把结论带回来。

## 5. 性能

只测三项都过了的形状。

每个形状跑三种：
- TIRx：`test-backend-ops perf -b HTP0 -o MUL_MAT -p '<正则>'`，`MM_SELECT` 保持默认。
- 原版(3)：照 FA R5 的做法关掉 TIRx 分支，`MM_SELECT` 保持默认。
- 原版(2)：同上，再设 `GGML_HEXAGON_MM_SELECT=2`。只测 q4_0 / q8_0 的 `n=8` 和 `n=512`：`n=1` 两种设置都走 HVX，f16 两种设置都走 fp16 HMX。

记 `us/run` 和 `TFLOPS`，以及每次的 `mm-kparams` 那行。三种交替跑 3 轮，取中位数。赢的标准还是 max(TIRx) < min(原版)。

**怎么读结果**（云端的估算，不是实测，不预告加速比）：

- `n=512`：TIRx 是 4 个激活块，每块 128 行，权重从 DDR 流 4 遍；q4_0 / q8_0 还要反量化 4 遍。原版默认路径把激活量化成 int8，同样的 VTCM 能放下多一倍的行，再加上 int8 HMX 本身更快。所以对原版(3) 预计会输。和原版(2) 比才是同一种算法的对比。
- `n=1`：TIRx 用 HMX（补到 32 行），原版用 HVX。两边都应该卡在 DDR 带宽上：权重 q4_0 33 MB，q8_0 62 MB，f16 117 MB。

## 6. 带回来

每个形状一行：

| 键 | 哈希对上 | clean | 毒值 | 命中打印（clean / perf） | TIRx us | 原版(3) us | 原版(2) us | 原版 kernel_type（3 / 2） | TIRx/原版(3) | TIRx/原版(2) |

另外带回：
- 门禁的通过数。
- 第 2 节打印的原有矩阵乘键。
- 三种 type 的回退结果（`n=7`）。
- hwinfo 那行日志。
- 有 FAIL 的话：那一组的 `.o` 哈希、日志和误差。本地不改代码。

测完把设备恢复成原版，关掉后台进程。
