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

# FLASH_ATTN_EXT prefill on the phone: TIRx vs native HTP

Instructions for the AI that runs the device side (SM8750, `-b HTP0` only).
Goal: per shape, the TIRx/native time ratio and each side's HMX utilization,
to decide whether flash attention prefill is worth optimizing. Rules as in
[DEVICE_TEST.md](DEVICE_TEST.md): correctness before perf, host lib and skel
rebuilt and deployed as a pair, stop the device's background stack after the
run. Measure only; do not change the kernel.

(The rest is in Chinese, as handed to the device-side AI.)

---

## 0. 第一次上机的结论（2026-12-15）

第一次上机 P1–P4 全部 FAIL。上次报告的根因（`head_rows` 形参名）**不成立**：

- `head_rows(t, head_stride, h, ...)` 算的是 `h * head_stride + r0`。
- K/V 调用时传进去的就是 `kv_head_rows`。

云端核对过三件事：

- P2 生成的 TIR 里，K 的 DMA 源地址是 `K[v_4 * 8192 + …]`。
- harness 跑了 9 种多 KV head 组合，全部 CLEAN。gap 行填了 NaN，读到 gap 就会 FAIL。
- 测试 `test_flash_attn_ggml_prefill_cases_read_each_kv_head_at_its_view_stride`：把 K 的步长故意改回 `nkv`，它确实 FAIL。

所以问题在手机这边，最可能是下面两种：

- 编 `.o` 时没传 `kv_head_rows=2*kv`，或者用了旧代码。
- 接线时 K/V 的 shape 或指针传错了。

为了排除第一种，**下面第 2 节改成用 `make_ggml_kernel`**，并且编完先打印核对。

## 0.21 R16–R25 里程碑结项（SDK C 后端 + HMX 融合 O 累加 + 动态形状 + 因果跳块）

Priority 1（`FLASH_ATTN_EXT` prefill）已在 **`bd7d30f15`（R25）** 上完成 SM8750 真机闭环，随机 mask 与真实 `4096×4096` 因果 mask 下全形状严格胜出 native HTP，并支持运行时动态 `nq` / `nkv` / `kv_head_rows` 与非对齐尾部（`nb=511`）。

**R16 → R25 核心演进**

- **R16（`ec60e5add`）**：新增 Hexagon C 代码生成后端（`codegen_c.py`，`backend="c"`），将 TIRx 降级为 C11 `Q6_*` HVX 内建函数并由高通 SDK `hexagon-clang` 编译（保留默认 `backend="llvm"` 不变），彻底绕开上游 LLVM 23 的 `V30` / `qf32` 溢出缺陷。
- **R17（`fde428339`）**：新增 `tirx.hexagon.hmx_push_acc` / `hmx_push_acc_masked`，将 `O = diag(alpha) * O + P * V` 融合到 fp16 HMX 累加器中，消除 f32 `o_acc` 占用（VTCM 可容纳更大 `q_rows`：P1 `144→216`、P2/P3 `128→192`、P4 `48→71`）。
- **R18（`2bbcc6052`）**：单步/流水与融合 O 路径定型，静态 4 形状加速比提升至 `1.11×–2.03×`。
- **R19（`2b723536a`）**：`nq`、`nkv`、`kv_head_rows` 升级为运行时 `PrimVar`，3 个动态符号覆盖 P1–P4 及任意非对齐尾部（`nb=511` 验证通过）。
- **R20–R23（`ce2695e3c` → `7019c1abe`）**：补齐整 KV 块全 mask 跳过（因果 mask P1 跃升至 `1.21×`）、修复 `codegen_c` 中 `scan_mask`/`softmax` 精准 `noinline` 分拆与常量内联，消除 R21 P4 栈溢出与 R22 `exp2` 栈重载，恢复 `12–13` 包/轮、0 栈重载。
- **R24–R25（`335ea224f` → `bd7d30f15`）**：`scan_mask` 按 4-chunk 非展开彻底清零栈溢出（栈帧 `3,840 B → 8–32 B`，循环 `vmem(r29)=0`）；`reduce_block_flags` 改用 HVX `Vuw_vcl0_Vuw` 兼顾 LLVM 23 与 C 后端；通过现有 `block_state[24..26]` 实现 0 额外 barrier / 0 额外 VTCM 的跨 head `kb_span` 缓存，并恢复单屏障 Stage 0（就地 `PREPARE_MASK`）。

**R25 SM8750 真机最终基线（`bd7d30f15`，`backend="c"`，`workers=6`，`-b HTP0`，3 轮中位数，ms）**

主机门禁全过：`ruff` / ASF header、`test_codegen_c.py` 8/8、`test_machine_verifier.py` 5/5、`test_qf_spills.py` 7/7（0 qf spill）、lite `flash_attn` 14/14。反汇编：67 个 `noinline` helper，0 个 `HVX_Vector` 形参，最深调用链 `6,016–6,912 B`，`scan_mask` 与 `exp2` 循环均 `0` 次栈向量读写。真机 9/9 clean gate 全部 PASS（`bad_elements = 0`，含 P4 `nb=511` 动态尾部 `max_abs = 1.15e-3`）：

| 场景 / 形状 | 动态内核布局 (`q_rows / m_tiles`, VTCM) | R25 TIRx (ms) | native (ms) | 加速比 (native/TIRx) |
|---|---|---:|---:|---:|
| 随机 P1 (`hsk=128, nh=8, G=4, 4096×4096`) | K1 `bc=1024` (`216/27`, 8,267,904 B) | **55.554** | 63.265 | **1.14×** |
| 随机 P2 (`hsk=256, nh=4, G=6, 4096×512`) | K23 `bc=512` (`192/36`, 7,852,928 B) | **7.415** | 14.519 | **1.96×** |
| 随机 P3 (`hsk=256, nh=4, G=6, 16384×512`) | K23 `bc=512`（与 P2 共用同一动态内核） | **26.328** | 54.460 | **2.07×** |
| 随机 P4 (`hsk=64, nh=8, G=8, 4096×4096`) | K4 `bc=2048` (`71/18`, 8,388,480 B) | **88.157** | 107.114 | **1.22×** |
| 随机 P4 (`bc=1024` 配方) | K4b `bc=1024` (`144/36`, 7,570,304 B) | **92.564** | 107.114 | **1.16×** |
| 因果 P1 (`4096×4096` 下三角 mask) | K1 `bc=1024` | **35.921** | 45.329 | **1.26×** |
| 因果 P4 (`4096×4096` 下三角 mask) | K4b `bc=1024` | **57.437** | 60.115 | **1.05×** |
| 因果 P4 (`4096×4096` 下三角 mask) | K4 `bc=2048` | **58.709** | 60.115 | **1.02×** |

Priority 1 结项，主线转入 Priority 2：`MUL_MAT`（见 [MUL_MAT_DEVICE_TEST.md](MUL_MAT_DEVICE_TEST.md)）。

## 0.20 R15：补齐 P1 最后 1.8% 差距（冲 4/4 默认预算严格胜出）

R14 之后，P2（1.531×）、P3（1.560×）、P4（1.084×）均已严格快于 native，仅 P1 差 1.17 ms（64.508 vs 63.342 ms，且需要手动 `budget=7567488`）。本轮纯 Python 改动三处通用瓶颈（`bc=64` 路径不变）：

1. **`layout()` 按 worker 整除 + 整 32 行 tile 对齐（`bc >= 128`）**：
   - 在默认 8 MiB 预算下，当对齐到 `workers` 整倍数且填满整 32 行 tile 能降低 `total_worker_waves * blocks`（或同块数下减少总行 tile）时优先采用。
   - P1 `bc=1024` 在**默认 8 MiB**下直接选出 `br=144, mct=18, blocks=29`（总行 tile 从 `519` 降到 `512`，0% 填充行浪费，无需再传 `budget=7567488`）；P2/P3（`bc=512`, `br=128, mct=24`）与 P4（`bc=2048`, `br=48, mct=12`）保持最优不变。
2. **合并 token-major `Out`（及 `token_major` `Q`）的 `G` 条跨步 DMA 为 1 条连续 2D DMA**：
   - 当 `interleave` 且 `dv == width`（P1–P4 全部满足）时，同一 token 的 `G` 个 head 在 `o_acc` 与 `Out` 中均连续，直接发 1 条宽度 `G * dv * 4` 字节的 2D DMA（P1/P4 `2048 B`，P2/P3 `6144 B`），替代原来 `G` 条跨步 DMA（P1 `4×512 B`、P4 `8×256 B`）。
3. **首块 `accumulate` 直接覆写 `o_acc`，消除每块预清零与一道全队 barrier**：
   - `first == 0` 且 `t == 0` 时直接写 `pv0`/`pv1` 到 `o_acc`（省掉 `o_acc` 读、乘 `alpha`、加 `pv` 及每块前的 `o_acc` 清零写），将 `m_run`/`l_run` 初始化并入 `tiles_from_rows(q_tiles)` 并省去两者之间的 barrier（P1 少 232 次、P4 少 688 次）；满 tile 块在 `O = o / l` 中也省去逐行边界判断。

**R15 SM8750 真机实测（`98dfef0e2`，全部默认 8 MiB budget，3 轮交替中位数，ms；44/44 PASS，`bad_elements = 0`）**

| 形状 | R15-A TIRx | native | 加速比（native/TIRx） | 严格胜 | 相对 R14-A | 实际 VTCM |
|---|---:|---:|---:|---|---:|---:|
| P1（`bc=1024`，默认 budget） | 62.772 | 63.265 | 1.008× | 是 | −2.69% | 7,568,256 B |
| P2（`bc=512`） | 9.272 | 14.519 | 1.566× | 是 | −2.19% | 7,116,672 B |
| P3（`bc=512`） | 34.493 | 54.460 | 1.579× | 是 | −1.25% | 7,116,672 B |
| P4（`bc=2048`） | 100.150 | 107.114 | 1.070× | 是 | +1.39% | 7,982,592 B |

P1–P4 首次实现 **4/4 全部在默认预算下严格快于 native**（P1 采样 62.706–62.777 vs native 63.248–63.306 ms，max_abs 误差与 native 持平或更低）。

## 0.19 R10–R14 归因与修复：`tile_flags` 改为 64 位位掩码（在 HVX `scan_mask` 内打包，消除 HMX 线程标量 `memuh`）

**R10–R13 SM8750 真机消融结论（workers=6，三轮交替中位数，ms）**

- R10 对 #42（`bab0ddff2`）做 A/B/C/D 消融：`PREPARE_MASK`（A vs B）与 `INTERLEAVE_HEADS`（C vs D）均为净正收益；全部净回归集中在 `SKIP_MASKED_TILES`（B→C：P1 `74.68 → 66.55 ms`、P4 `141.78 → 103.67 ms`）。
- R12 强制走无掩码 HMX 路径后，同一批 `.o` 的 P1 A 降到 `64.79 ms`、P4 A 降到 `99.04 ms`，排除 `scan_mask` 与调度因素。
- R13 三路拆分（`D1` 只做 `pack_flags` 仍跑无掩码 HMX 循环；`D2`/`D3` 分别只开 QK/PV）：`D1` 单独就吃掉全部回归（P1 `+8.11 ms`、P4 `+32.04 ms`），`D2` 与 `D3` 各占一半；真正跳块比不跳块反而净快 `0.36 / 1.08 ms`。
- 根因：HMX 线程在 HVX 并发读写 VTCM 时，按 `64 × uint16_t` 逐行做标量半字 `memuh` 读 VTCM（P4 共约 211 万次 `memuh`，P1 约 107 万次），在 HMX 发射前产生了严重标量访存停顿。

**R14 改动（`hmx_push_masked` ABI 升级为 `const uint64_t*`）**

- `tirx_hexagon_hmx.h` / `.c` / `hmx.py` / `harness/interp.py`：`flags` 从每行 tile 64 个 `uint16_t`（128 B）改为 1 个 `uint64_t` 位掩码（8 B，8 字节对齐，bit `k` = tile `k` 有效），VTCM 缩减 16×。
- `flash_attn.py`：`tile_flags` 改为 `(2 * mct,)` `uint32`（`stages=3`）；`scan_mask` 在 HVX 内用 `V_vmux_QVV` + 4 轮 `V_vror_VR`/`V_vor_VV`（移位 2/4/8/16 字节）+ 4 次 `R_vextract_VR` 直接打包 64 位位掩码写入 `tile_flags`。
- `tirx_hexagon_hmx.c`：删除标量半字读取逻辑，每条最多 64 行在 `hmx_bias` 之前每行用 1 条 64 位 `memd` 预加载 `flags[r0 + i] & full_mask` 到栈上 `row_masks`；全 1 / 全 0 走快路径，稀疏路径用 `__builtin_ctzll` 在寄存器内迭代；`dot_tiles` 强制内联并带 `n <= 32` 快路径；跨 64 行分条前执行 `drain_memory()`。

**R14 SM8750 真机实测（独立 runner，3 轮交替中位数，ms；clean 门禁 8/8、全部 44/44 次 PASS，`bad_elements = 0`）**

| 形状 | R14-A TIRx | native | 加速比（native/TIRx） | 严格胜 | vs R10-A | vs R10-C（关 skip） |
|---|---:|---:|---:|---|---:|---:|
| P1（`bc1024`, `budget=7567488`） | 64.508 | 63.342 | 0.982× | 否（差 1.8%） | −9.00 ms | −2.04 ms |
| P2（`bc512`） | 9.479 | 14.512 | 1.531× | 是 | +0.10 ms | — |
| P3（`bc512`） | 34.931 | 54.507 | 1.560× | 是 | +1.69 ms | — |
| P4（`bc2048`） | 98.774 | 107.105 | 1.084× | 是 | −39.29 ms | −4.90 ms |

## 0.18 调优报告（R5）之后：修 workers≠6；跳过整块被 mask 的 32×32 块；GQA 改成 token-major；mask 在扫描时预处理

**R5 结论**（本地，tvm-tirx `c9560f7`，3 轮中位数，ms，native / TIRx）：

- P1 63.445 / 67.017（0.947×，输）
- P2 14.443 / 9.292
- P3 54.486 / 34.120
- P4 107.347 / 104.666

**P1 差在哪**（云端读源码和建模的结论，不是实测）：

- native 按「KV 块 × 32 行 tile」记一张 `tile_mask`。整块是 -inf 的 32×32 块，QK 不算，O 更新走跳过的版本，softmax 也跳过对应的 64 列。
- native 的 GQA 是 token-major 叠行：一个 32 行 tile 是 32/G 个位置。在 test-backend-ops 的 mask 下，约 6% 的块整块被 mask。
- TIRx 按 head 叠行，而且一块都不跳。
- 按实际算的量折算，P1 两边的算力持平：native 4.07 TFLOPS，TIRx 4.10 TFLOPS。

**这一轮的两个 PR**

1. PR #41（已合，main `4c1067d`）修 `workers != 6` 的 bug。
   - 原因：`tirx.parallel_launch` 下发时 `num_task = 0`，所以不管 `hxl.device_entry(workers=W)` 写的是几，runtime 都起满 6 个任务。
   - W=2：6 份私有 VTCM 超出预算，runtime 的检查直接中止。这就是 R6 的崩溃。
   - W=4：第 5、6 个任务分不到迭代，worker id 没有写，读到的是垃圾。R1 的数值 FAIL 很可能就是它。
   - 现在 W>1 的 team 会把 `num_task` 设成 W。
   - **所有 team 内核的 `.o` 都变了**：`bc=64` 的两个哈希不再是 `8d3b0597…` / `274eadbb…`。新的对照哈希请在本地算一次，记下来。
2. PR #42（本轮）有五处改动：
   - HMX 新增 `hmx_push_masked(out, act, wt, scales, nr, nc, nd, flags, mode)`。每个行 tile 有一行 halfword 标志，每个列 tile 占一个。`S = Q Kᵀ` 用 `SKIP_COLUMNS`，没标的块不算；`P V` 用 `SKIP_DOTS`，只累加标了的块。runtime shim（`tirx_hexagon_hmx.c` / `.h`）改了，**skel 必须重编**。
   - stage 0 加了 `scan_mask`：每个 KV 块、每个行 tile 扫一遍 mask，记下哪些 32 列的块里有 key 被保留。对应 llama.cpp 的 `fa_scan_mask_strip_hvx`。
   - `INTERLEAVE_HEADS`：G>1 时叠行改成 token-major，第 `i*G+g` 行是 head g 的位置 i。Q 和 Out 的 DMA 按步长 G 拷。
   - `PREPARE_MASK`：G 整除 32 时（P1 的 G=4、P4 的 G=8），扫描时顺手把 mask 写回成 `mask * log2e`，被 mask 的写 -32768，两半也交错好。这样 Pass 1 只做一次加法。P2/P3 的 G=6，不做预处理。
   - softmax 还是走完所有有 key 的 64 列。在列循环外面加任何分支（按行 tile 限定列范围，或者整个行 tile 跳过），LLVM 都会在 Pass 2 里把 exp2 的常量溢出到栈上：P4 bc=2048 从 14 包变成 16–17 包。所以这一版不跳 softmax。

**云端数字**（v79 汇编和模型估计，不是实测）：

| 配置 | Pass 1 + Pass 2（包 / 128 个分数） | 扫描（包 / 128 个分数） | 整块被 mask 的 32×32 块（test-backend-ops mask） | 同上（causal mask） |
|---|---|---|---|---|
| P1 bc1024 budget=7567488 | main 7 + 15 → 5 + 14 | 约 1.2 | 5.8%（head-major 只有 2.9%） | 49.5% |
| P2 bc512 | 7 + 14 → 7 + 14 | 约 0.3 | 5.7% | 5.9% |
| P3 bc512 | 同 P2 | 约 0.3 | 5.5% | 1.5% |
| P4 bc2048 | 7 + 15 → 5 + 14 | 约 0.6 | 6.2% | 49.6% |

- 分块和 R5 一样：P1 q_rows 142、29 块；P2/P3 4 块；P4 86 块。VTCM 多了一份标志，大小是 3 × 128 B × 行 tile 数（P1 多 6.9 KB）。
- 这四个配置都是 0 个 qf spill。按 `test_qf_spills.py` 的计法：P1 的 110 个向量 spill 里 qf 是 0 个，P4 是 196/0，P2/P3 是 52/0。
- `SKIP_MASKED_TILES = False` 且 `INTERLEAVE_HEADS = False` 时，机器码和 main `4c1067d` 一样：汇编除了调试行号，逐行相同。
- 不预告加速比，以真机为准。

**本地步骤**

1. 切到 main（要含 #42 的合并提交）。**重编 tvm-tirx 的 C++**：新 op `tirx.hexagon.hmx_push_masked` 和 #41 的 codegen 改动都在 C++ 里。**重编 skel**：shim 改了。
2. 跑门禁。括号里是云端的结果：
   - `python -m pytest tests/python/backend/hexagon/codegen`（21 passed、3 skipped）
   - `python -m pytest tests/python/backend/hexagon/runtime`（14 passed）
   - `python -m pytest tests/python/backend/hexagon/harness/test_hmx.py`（19 passed）
   - `python -m pytest tests/python/backend/hexagon/lite/test_kernels.py -k flash_attn`（80 passed，约 15 分钟）
3. 照第 2 节编默认的 57 个内核（bc=64），记下两个 `.o` 的新哈希。
4. 编 R5 的配置，都是 workers 6：
   - P1：`make_ggml_kernel(128, 8, 4, 4096, 4096, bc=1024, budget=7567488, workers=6)`
   - P2 / P3：`bc=512`
   - P4：`bc=2048`

   在调用 `make_ggml_kernel` 之前设好模块开关，每个变体各编一套 `.o` 和 skel：

   ```python
   VARIANTS = {
       "A": {},                                    # 默认：跳块 + token-major + 预处理
       "B": {"PREPARE_MASK": False},               # 只去掉预处理
       "C": {"SKIP_MASKED_TILES": False},          # 只留 token-major
       "D": {"SKIP_MASKED_TILES": False, "INTERLEAVE_HEADS": False},  # 机器码 = main 4c1067d
   }
   for key, value in VARIANTS[variant].items():
       setattr(flash_attn, key, value)
   ```

   A 和 D 跑全部 4 个形状，B 和 C 只跑 P1、P4。每个变体先过 clean → 毒值 → 回退，过了再测 perf。
5. perf：每个变体跑 3 轮，和 native 交替，取中位数。赢的标准还是 max(TIRx) < min(native)。
6. causal 对照，用一个本地补丁，不进仓库。test-backend-ops 的 FA 用的是随机块 mask。在 `tests/test-backend-ops.cpp` 的 `init_tensor_kq_mask` 里，`ggml_fp32_to_fp16_row(...)` 那一行的前面加上：

   ```cpp
   if (getenv("TIRX_FA_CAUSAL")) {  // FA_PREFILL_DEVICE_TEST.md 0.18: causal, queries = last ne1 positions
       for (size_t i = 0; i < data_f32.size(); i++) {
           const int64_t i0 = i % ne0, i1 = (i / ne0) % ne1;
           data_f32[i] = i0 <= i1 + (ne0 - ne1) ? dis(gen) : -INFINITY;
       }
   }
   ```

   设 `TIRX_FA_CAUSAL=1`，跑 A 和 D 的 P1、P4，正确性和 perf 都要，同样和 native 比。native 还会跳过整个被 mask 的 KV 块和 softmax 的列，而 TIRx 这一版只跳 HMX 的块，所以 causal 下差距预计会变大。这组数字是下一步（按整个 KV 块裁剪）的依据。
7. 带回来：
   - 门禁的通过数，以及 bc=64 的两个新哈希。
   - 每个形状 × 变体：clean / 毒值 / 回退的结果，3 轮的时间和中位数，同一轮 native 的中位数。
   - causal 下 P1 / P4 的 A、D 和 native。
   - 有 FAIL 的话：带回那一组的 `.o` 哈希、日志和误差，本地不改代码。

## 0.17 `73eea211e` 真机复测归因与修复：消除 Pass 2 `sp_tiles` 别名阻塞 SWP + 恢复 6 线程负载均衡

**`73eea211e` 真机实测结果（SM8750 / HTP0，相对 #40 与 native）**

- 四档 `bc = 256, 384, 512, 1024` 全部通过正确性门（clean、毒值、回退），`bc=64` 两个对象哈希与 #40 一致。
- **P2 / P3 全档大幅提速**：最佳 `bc=512` 分别降到 **8,531 µs**（`0.587×` native，快 **41.3%**）和 **31,214 µs**（`0.569×` native，快 **43.1%**）；`bc=1024` 降幅约 20%。
- **P1 / P4 呈明显剪刀差**：`bc=256` 分别快 12.6% / 16.5%，`bc=384` 快 6.1% / 5.2%，但 **`bc=512` 反慢 4.8% / 2.0%，`bc=1024` 反慢 16.3% / 12.2%**（P1 `68,700 → 79,901 µs`，P4 `112,971 → 126,742 µs`）。

**线性回归定位两处根因（`ns/step = A + B × (64/bc)`，残差 < 2 ns）**

1. **Pass 2 原地读写 `sp_tiles` 破坏了 LLVM 软件流水（SWP）**：
   - P4 上按 `64/bc` 拟合：每行对固定开销 `B` 如预期从 **301 ns 骤降到 120 ns**（-60%，32 行打包 `exp_f32` 与 VTCM 减块生效），但内层每 `h` 步渐近开销 `A` 从 **58.3 ns 飙升到 77.7 ns**（**+19.3 ns/step**，P1 上 `77.2 → 88.5 ns/step`）。
   - 原因：`CodeGenLLVM::AddAliasInfo` 按 `TensorVar` 分配 TBAA 节点。#40 中 Pass 2 读 `s_tiles`、写 `p_tiles`（TBAA 互不别名），LLVM `MachinePipeliner` 将 Pass 2 流水到 **17 包/步**；`73eea211e` 改成读写同一个 `sp_tiles` 且 `tile` 步长 2048 B / 4096 B 超出 HVX `s4_7Imm` 偏移范围，跨迭代和同迭代 `s.vstore(0) → s.vload(1)` 无法去别名，Pass 2 退化回约 30 包/步（+13 包 ≈ +19 ns/step）。P2/P3 因 `d=256` 受 HMX 制约把该回归掩盖了，P4（`d=64`）与 P1（`d=128`）在 `bc=512/1024`（每行对 8/16 步）暴露无遗。
2. **`hxl.parallel(mt)` 破坏了 6 线程负载均衡**：
   - #40 按 `mt × 16` 行对并行（不均衡 < 1%）；`73eea211e` 改成按 `mt` 个 32 行 tile 并行后，`P1 bc=1024`（`mt=21`，21 % 6 = 3）不均衡达 **+14.3%**，`P1 bc=512`（`mt=43`）达 **+11.6%**，`P4 bc=512`（`mt=57`）达 **+5.3%**，`P2/P3 bc=384/1024` 达 **+9.1%**。
3. **测试断言 bug**：`test_kernels.py:758` 的 `"p_tiles" not in script` 因 `"p_tiles"` 是 `"sp_tiles"` 子串而误报（69 passed / 1 failed）。

**本轮修复（仍只改 Python，`bc=64` 保持逐字节不变）**

1. **每线程私有 1 行对暂存槽 `s_row`（`(ct, 64)` f16，6 线程合计仅 6–24 KB）**：
   - 保留 `sp_tiles(3)` 全部 25% S/P VTCM 收益。
   - Pass 1 变为 **只读 `sp_tiles` + `mask`、只写 `s_row`**（连续 128 B 步长，TBAA 与 `sp_tiles` 严格分离）；
   - Pass 2 变为 **只读 `s_row`、只写 `sp_tiles`**（TBAA 严格分离，且内层 `for h` 活跃向量完全回到 #40 的 `m_pair` + `total[0..1]`，无额外寄存器压力），恢复 Pass 2 的 LLVM SWP。
2. **扁平 4 B/行状态 + `hi.split(mt * 16)` 32 行分批 `exp_f32`**：
   - `m_run` / `l_run` / `alpha` 保持每行 4 B（1-D `(rows,)`）。
   - `softmax_streamed` 用 `hi.split(mt * 16)` 按行对均分给 6 个线程（全形态不均衡降至 < 1%–2%），每线程按最多 16 行对（32 行）分批：先逐行对完成 Pass 1 → 标量 `max` 更新 `m_new`（不调 `exp_f32`）→ Pass 2 → 写 `w_mnew`/`w_sums`，每批末尾仅调 **1 次向量 `hi.exp_f32`** 批量更新 32 行的 `m_run` / `alpha` / `l_run`（整批走 `vloadu`/`vstoreu`，尾批走标量读写，线程间按行区间完全不相交）。
   - `accumulate` 恢复 `hxl.parallel(mt * 16)`，按行对标量读 `alpha` 后 splat 并外提到 `dvt` 循环外，消除 `accumulate` 负载不均。
3. **修复 `test_kernels.py` 断言与补测**：
   - 用词边界正则 `\bsp_tiles\b` / `\bs_tiles\b` / `\bp_tiles\b` / `\bs_row\b`；
   - 新增 `test_flash_attn_streamed_split_batches_are_clean`（`mt=7`、`workers=1/6`，同时覆盖非 32 对齐 `row0` 的整批 `vloadu`/`vstoreu` 与尾批路径）；`layout()` 增加 `workers` 参数使单/多线程私有 VTCM 统计精确匹配。

**下一步（构建机与真机验证）**

1. 构建机跑全量单测与代码生成门禁：
   - `python -m pytest -v tests/python/backend/hexagon/codegen`（确认 `test_qf_spills.py` 0 `qf32` 溢出，并可顺便用 `-print-after=pipeliner` 或反汇编核对 Pass 1 / Pass 2 主循环包数回到 ~8 + 17 包）；
   - `python -m pytest -v tests/python/backend/hexagon/lite/test_kernels.py -k flash_attn`（确认 70/70 全绿，含新增的 `test_flash_attn_streamed_split_batches_are_clean`）。
2. 默认 `bc=64` 核对 57 内核哈希不变（`8d3b0597…` / `274eadbb…`）。
3. SM8750 重测 `bc = 256, 384, 512, 1024`（clean → 毒值 → 回退 → 3 轮中位数），重点观察 P1/P4 在 `bc=512`、`bc=1024` 是否消除 `73eea211e` 的回归并追平/超过 native。
4. 若全部过关，在最佳 `bc` 上单变量消融 `-DTIRX_HEXAGON_BARRIER_NO_SYNCHT`。

## 0.16 #40 真机复测之后：打包 32 行状态、原地复用 `sp_tiles`、提前释放 DMA 槽位、批量 Q/Out DMA

**#40 实测结论与瓶颈归因**

- #40（`b16ef85c`）在 SM8750 / HTP0 上的 bc 扫描全部通过正确性门（clean OK、poison FAIL、回退 OK/OK）：
  - P2 / P3 最佳均为 `bc=512`：**9,451 µs** / **35,530 µs**（比 native 快 **35.1%**，`0.649×`），但在 `bc=1024` 反弹到 12,868 / 43,959 µs。
  - P1 / P4 最佳为 `bc=1024`：**68,700 µs**（`1.070×`）/ **112,970 µs**（`1.046×`），`bc=128` 仍慢 2.70× / 3.06×。
- 对 20 组实测数据按 `kv / bc` 做斜率拆解并核对源码，指向三处结构性开销（详见 [STRATEGY.md](STRATEGY.md)）：
  1. **每 `(row, kv_block)` 的 softmax 尾声开销（约 32 ns/行/块，与 `d` 基本无关）**：`softmax_streamed` 对每一行单独调一次 32-lane 的 `hi.exp_f32`（浪费 31/32 通道），且 `m_run` / `l_run` / `alpha` 每行占 128B。P4（26.2 万行）和 P1（13.1 万行）受此拖累最重。
  2. **VTCM 约 38%–62% 可回收浪费**：`s_tiles` 与 `p_tiles` 分开双缓冲（P4 `bc=512` 合计 5.12 MiB），`k`/`v`/`mask` 统一开 4 份槽位（`DEPTH=4`），`m_run`/`l_run`/`alpha` 占 512 B/行。导致 `bc=1024` 时 `Br` 崩塌（P2/P3 `q_blocks` 从 5 暴涨到 20，P3 K/V DMA 达 1.34 GB；P1/P4 `q_blocks` 分别达 40 / 52）。
  3. **Q/Out 的 `G` 个 head 拷贝逐个 `dma_wait(0)` 串行化**，以及 PR #31/#34 遗留的 barrier / HMX 前 `syncht` 尚未消融。

**这一轮改动（只改 Python，不改 `bc=64` 路径）**

1. **打包 32 行状态（`streamed`，`bc >= 128`）**：
   - `m_run`、`l_run`、`alpha` 从 `(rows, 32)` 缩到 `(mct, 32)`（32× 压缩，每行 4B）。
   - `softmax_streamed` 按 32 行 tile 并行（`hxl.parallel(mt)`）：Pass 1 用 `V_valign_VVI(..., 4)` 将 16 对行的最大分数打包进 1 个 HVX 向量，`f16_to_f32` 展开成 32 行 f32，**每 32 行只调 1 次 `hi.exp_f32`**（且在 `exp_f32` 前先存 `m_run`，零额外活跃向量，保证 0 `qf32` 溢出）；Pass 2 用 `splat_lane_f32` + `V_vror_VR(4)` 广播 `m_pair`，行和同样用 `V_valign_VVI(..., 4)` 打包，1 条向量指令更新 `l_run`。
   - `accumulate` 每 32 行只读一次 `alpha` 并将 `a0`/`a1` 外提到 `dvt` 循环外；最终 `O = o / l` **每 32 行只调 1 次 `hi.inverse_f32`**。
2. **原地复用 `sp_tiles`（`stages=3` 替换 `s_tiles(2) + p_tiles(2)`）**：保持 HMX `QK`/`PV` 重叠且无数据竞争，S/P VTCM 减少 25%。
3. **`hxl.stream` 支持按 load 独立提前释放槽位（`k` 2 槽、`v`/`mask` 3 槽，转换型 KV 为 `k`/`v` 2 槽、`mask` 4 槽）**：P1–P4 的 `q_blocks` 大幅下降（例如 P1 `bc=512` 18→12、`bc=1024` 40→25；P2/P3 `bc=512` 5→4 且 `mt=24` 整除 6 线程、`bc=1024` 20→9；P4 `bc=512` 25→18、`bc=1024` 52→36）。
4. **批量 Q/Out DMA（`hi.copy_all`）**：每个 Q-block 的 `G` 个 head 连续入队，只做一次 `dma_wait(0)`。
5. **`bc=64` 保持逐字节不变**：默认 57 内核对象哈希不变，仍作为构建管线对照。

**下一步（真机与本地验证）**

1. 切到本分支，跑本地编译与 harness 门禁（不用重编 C++，如已含 #38）：
   - `python -m pytest -v tests/python/backend/hexagon/codegen`（必须全绿，尤其是 `test_qf_spills.py` 确认 0 `qf32` 溢出）；
   - `python -m pytest -v tests/python/backend/hexagon/lite/test_lite.py -k "copy_all or early_release"`；
   - `python -m pytest -v tests/python/backend/hexagon/lite/test_kernels.py -k flash_attn`（含 `HARNESS_PREFILL_CASES` 全部 clean）。
2. 默认 `bc=64` 核对 57 内核哈希不变（`8d3b0597…` / `274eadbb…`）。
3. `bc` 扫描：`bc = 256, 384, 512, 1024`，照 0.15 节流程走 clean → 毒值 → 回退 → 3 轮 perf 中位数（并与 #40 和 native 同表对比）。
4. **单独做一次 `syncht` 消融（在最佳 `bc` 上，不混入代码改动）**：在 skel 中加 `-DTIRX_HEXAGON_BARRIER_NO_SYNCHT` 先过 clean/poison/fallback，再测 perf，确认 barrier `syncht` 的真实耗时与必要性。

## 0.15 本地那份"追不平是物理约束"的总结之后：softmax 照原版改成 fp16 + exp2；harness 补上 P1–P4 的调度

**结论**

- 总结里"原版靠 L1 一趟读完 S""VTCM 放不下原版的参数"两条和原版源码（llama.cpp `4fd791031` 的 `flash-attn-ops.c`）不符：
  - 原版也是两趟（`fa_softmax_quad_s_max_add`、`fa_softmax_quad_exp_sum`）。`rb_l1` 只在 Bc≤256 时用，原版在 P1–P4 上的 Bc 是 1024–1344，走 VTCM 行缓冲。
  - VTCM 的差别在布局：原版把 O 存成 fp16 tile，TIRx 存成 f32。
- 真正的差距是 softmax 每个分数的指令数。旧版用 f32（一个向量 32 个分数）和通用 `exp_f32`。
- 这次的改动（#40），只改 Python：
  1. bc≥128 的 softmax 照原版改成 fp16，不要行缓冲：一对行保持 tile 里的交错排列，一个向量 64 个分数。
     - S 以 log2 为单位：QK 的列 scale 乘了 log2e（原版在 `htp-kparams.cpp` 里也是这么做的）。mask 乘 log2e 后加上。
     - mask≤-16 的键、最后一个短块之外的键，分数置成 -65504。这和原版的 `v_threshold`、`v_neg_inf` 一样。
     - 结果写回 S，第二趟只读 S。
  2. exp 换成定点的 `2**x`（新的 `hi.exp2_neg_f16`），是原版 `hvx_vec_exp2_neg_f16` 的 v81 写法，一个向量 15 条指令。
     - SM8750 是 v79。原版在 v79 上走的是 6 阶多项式，一个向量约 26 条。
     - v81 版只多用了一条带舍入的转换 `Vh_equals_Vhf_rnd`。v79 上换成截断的 `Vh_equals_Vhf`。所有 f16 的 x≤0 逐个核对过：结果不小于 2^-14 时相对误差都在 0.1% 以内；更小的结果是 f16 的非规格化数，误差不到一个最小非规格化数（2^-24）。
  3. 行和用 qf32 在寄存器里累加，不落栈。
  4. 两趟循环允许 LLVM 软件流水，仍然不展开。
     - v79 上浮点加减乘都是 qf 运算，走移位单元，每个包只能放一条。指令按这个瓶颈排过。
     - 云端 P4 bc=512 的汇编，每 128 个分数：旧版两趟是 22 + 174 = 196 个包，现在是 8 + 17 = 25 个包。
     - P1 bc=256、P2 bc=512、P3 bc=384 的主循环也是 8 + 16–17 个包。
  5. bc=64 不动。4 个 FA 的 `.o` 逐字节不变（`b795e00f…`、`274eadbb…`），所以 57 个内核的 `.o` 应该还是 0.14 节那两个哈希。
  6. harness 补了 P1–P4 的缩小版（`flash_attn.HARNESS_PREFILL_CASES`，测试 `test_flash_attn_prefill_schedules_are_clean`），以后 stage 级的改动在云端就能查出竞争。每个用例保持：
     - 和真实形状相同的 hs、G，bc 在流式区间；
     - 每个查询块至少 4 个 KV 块，P3 还带一个短块；
     - 两个查询块，第二个有填充行；
     - 两个 KV head、kv_view，以及 test-backend-ops 的 mask。
     - 本地上次两次 stage 重构（`s_tiles` 单缓冲、V 转置挪位置）在 harness 里只跑了一个小形状，是 clean 的，设备上却四个形状全错。
- 云端结果：
  - qf32 溢出：P1–P4 在 bc=128、256、384、512、1024 下抽了 12 组，全部是 0。
  - harness：FA 的 69 个测试（`test_kernels.py -k flash_attn`）全部通过，harness 用例都是 clean，包括新加的 4 个（每个 1–3 分钟）。误差和 f32 版同一量级，NMSE 约 5e-7（test-backend-ops 的阈值是 5e-4）。
  - `tests/python/backend/hexagon/codegen` 通过，包括机器验证器和 qf32 溢出测试。

**下一步**

1. 本地 `flash_attn.py` 上的改动（`SOFTMAX_KEEP_ROWS`、`MEASURED_BR`、`MEASURED_BC_SHAPE`、`stream_depth` 等）先 `git stash`，tvm-tirx 切到 main（包含 #40）。
   - 这次只改了 Python。如果 0.13 节已经按 #38 重编过 C++，不用再编。
2. 跑测试，不对就停下，带回输出：
   - `tests/python/backend/hexagon/codegen` 必须是 `16 passed, 3 skipped`。
   - `tests/python/backend/hexagon/lite/test_lite.py -k "exp2_neg or tile_pair_max"` 必须是 `2 passed`。
3. 默认参数（bc=64）按第 2 节编 57 个内核：`tirx_0.o` 必须是 `8d3b0597…d278d853`，`tirx_1.o` 必须是 `274eadbb…cc24f01f`。不同就停下。
4. bc 扫描：bc 取 128、256、384、512、1024。bc=64 的代码没变，用 0.13 节的数，不用重跑。
   - 384 的作用：4096 和 16384 都不是 384 的倍数，所以四个形状都会带一个 256 键的短块。短块那一支是这次新写的，要在真机上过一遍。
   - 每个 bc 照 0.13 节第 4 步做：
     - 用第 2 节的脚本，加 `bc=bc`，不加 `m_block`；
     - 记下两个 `.o` 的 SHA-256；
     - skel 整棵重编，host 库和 skel 成对部署；
     - P1–P4 跑第 4 节的 clean 和毒值；
     - clean 通过的形状跑第 5 节的 perf，3 次取中位数。
5. 判断：
   - clean 全部 OK：fp16 softmax 在真机上是对的。
   - 有 FAIL：带回失败那组的 `.o` 哈希、完整日志和 test-backend-ops 打的误差，本地不改代码。harness 只按 IEEE 模拟 qf 运算，看不到软件流水后的机器码；真机错了的话，下一轮我会给一步一步跑的版本（`STREAM_STEPS = ONE_STEP`）来排除流水的问题。
6. 测完把设备恢复成原版 skel，关掉后台进程。

性能预期：0.13 节同样 bc 的数里，softmax 约占八成，包数少了约 8 倍。所以总时间应该明显下降，最好的 bc 也可能变。这只是估计，以实测为准。

带回来，每个 bc、每个形状一行，和 0.13 节同一个表：

| bc | 形状 | `tirx_0.o` SHA-256 | clean | 毒值 | TIRx us（中位数） | 原版 us | TIRx/原版 |

## 0.14 0.13 跑完之后：根因在真机上确认了；更正第 2 节的脚本和 0.12 节的哈希归因

**结论**

- 真机结果（main `01eff01`）：bc=64、128、256、512、1024 五档，P1–P4 的 clean 全部 OK，毒值全部 FAIL，回退 OK。0.13 节列的五组历史失败点（P3 bc=512、P4 bc=256、P4 bc=512、P1 bc=1024、P2 bc=1024）全部通过，±inf 就是 qf32 溢出造成的。性能另外分析。
- 报告指出的两处文档问题都对，其实是同一个错：
  1. 第 2 节的脚本只编 4 个 FA，键还写成了 `tirx_fa_p1` …。skel 链接的是本地 `generate_kernels.py` 里 `make_kernels()` 的 57 个内核，FA 的符号是 `tirx_fa_prefill_p1` …，所以照第 2 节编出来的 `.o` 链接不进 skel。第 2 节已改成在 `make_kernels()` 的结果上替换 4 个 FA：替换前断言键已经在表里，并核对内核数是 57。
  2. 0.12 节把两个 `tirx_0.o` 哈希的差别归给 Z3，这不对。它们是两套内核：`8d3b0597…`（651 868 字节）是 57 个内核，`b795e00f…`（159 968 字节）是旧第 2 节只编的 4 个 FA。同一套 4 个内核，本地（Z3 关）和云端（编进了 Z3）都编出 `b795e00f…`，所以和 Z3 无关。0.10–0.13 节里出现的 `b795e00f…` 都是这 4 个内核的哈希，不能拿来和 skel 用的 `.o` 比。0.12 节那段已加更正。
- 0.10 节说"加不加 `-verify-machineinstrs`，`.o` 逐字节相同"，这句成立：本地用 57 个内核复核过。
- 第 4 节加了一条：换毒值宏以后，要删掉 skel 的构建目录重新配置。报告实测，在旧目录里重跑 cmake，缓存里的旧 flags 会盖过新的，毒值不生效，结果测出 OK。

**下一步**

这次只改文档，不用重跑。等性能那份报告分析完，再给下一步。

## 0.13 性能报告（bc 扫描）之后：softmax 改成流式，qf32 不再溢出；重跑 bc 扫描，验证根因

**结论**

- 报告里 bc 调大以后 ±inf 的五组（P3 bc=512、P4 bc=256、P4 bc=512、P1 bc=1024、P2 bc=1024），原因不是 VTCM 快满了：
  - bc=64 的 P1、P4 分别用了 98.0%、98.2%，都通过了。
  - 失败那几组，`layout()` 算的 VTCM 和实际分配的一样；真超了，runtime 会直接中止，不会算出 ±inf。
- 线索是 qf32 溢出。0.10 节为了绕开 LLVM 23 的 bug，关掉了 `handle-qfp-spills-refills`，代价是 qf32 值溢出到栈上时原样存。按 LLVM 源码的说明，寄存器里的 qf 值比存到内存的多 4 位，原样存会丢掉这 4 位。
  - 旧的 softmax 把一对行的 `bc/32` 个列向量同时放在寄存器里，bc 越大溢出越多：bc=64 是 10–28 个，bc=512 是 164–168 个，bc=1024 是 392–438 个。
  - 失败的都在溢出多的一侧，但没有干净的阈值：P1 bc=1024 加 `m_block=64` 有 204 个，也通过了。所以这只是线索，要靠这次重跑来验证。
- 这次的改动（#38）：
  1. bc≥128 时，softmax 按列流式处理。每对行把 S 走两遍，每步 64 列：第一遍求每行新的最大值，第二遍算 `exp(S - m)`、行和，并写 P。同时活着的向量数跟 bc 无关。
  2. 这两个列循环要求 LLVM 一步一步跑：不展开（`unroll=False`，LLVM 代码生成现在会加 `llvm.loop.unroll.disable`），也不做软件流水（新的循环注解 `codegen.disable_software_pipelining`，生成 `llvm.loop.pipeline.disable`）。展开和软件流水都会让好几步的向量同时活着，又会溢出。
  3. bc=64 还是原来的代码，第 2 节的 `.o` 逐字节不变。云端核对过，两个 SHA-256 和改之前一样。
- 云端结果：
  - P1–P4 在 bc=128、256、512、1024 下，qf32 溢出全部是 0。
  - bc=64 不变，还是 10–28 个，来自对"行对"循环的软件流水。这份代码在真机上通过了，这次不动。
  - harness 里 12 个配置（bc 从 64 到 1024）的输出和改之前逐位相同。
  - 新测试 `test_qf_spills.py` 在编译期检查这一点：失败的五组加 P2 bc=128，qf32 溢出必须是 0。对照组是同一个内核、行放在寄存器里，必须能数出溢出（P2 bc=128 是 50 个），证明这个检查会失败。

**下一步**

1. tvm-tirx 切到 main（包含 #38），**重编 C++**。这次改了 LLVM 代码生成，不重编的话循环提示不生效，溢出会回来，而且 Python 不会报错。
2. 跑测试：
   - `tests/python/backend/hexagon/codegen` 必须是 `16 passed, 3 skipped`，比 0.12 节多的 7 项是 `test_qf_spills.py`。
   - `tests/python/codegen/llvm/test_basic.py -k loop_hints` 必须是 `1 passed`。
   - 不对就停下，带回输出。
3. 默认参数（bc=64）按第 2 节编，`.o` 必须还是本地通过的那两个哈希：`tirx_0.o` = `8d3b0597…d278d853`，`tirx_1.o` = `274eadbb…cc24f01f`。不同就停下。（更正，见 0.14 节：当时的第 2 节只编 4 个 FA，编不出这个哈希，也链接不进 skel。现在的第 2 节已改好。）
4. bc 扫描：bc 取 64、128、256、512、1024。每个 bc 都用第 2 节的脚本，只把 `make_ggml_kernel(hs, nh, g, kv, nb, workers=6)` 改成 `make_ggml_kernel(hs, nh, g, kv, nb, workers=6, bc=bc)`。不加 `m_block`，保留 `-verify-machineinstrs`。每个 bc：
   - 记下两个 `.o` 的 SHA-256。
   - skel 整棵重编（第 2 节末尾的命令），host 库和 skel 成对部署。
   - P1–P4 跑第 4 节的 clean 和毒值。回退和 bc 无关，bc=64 跑过了，不用再跑。
   - clean 通过的形状，跑第 5 节的 perf，3 次取中位数。
5. 判断根因：
   - 上面五组现在 clean 都 OK：±inf 就是 qf32 溢出造成的。
   - 还有 FAIL：不止这一个原因。带回失败那组的 `.o` 哈希和完整日志，本地不改代码。
6. 测完把设备恢复成原版 skel，关掉后台进程。

性能可能比上次好，也可能差：没有溢出了，但 S 要读两遍。只有 bc=64 和上次的数能直接比，上次 bc=512 的数加了 `m_block`。

带回来，每个 bc、每个形状一行：

| bc | 形状 | `tirx_0.o` SHA-256 | clean | 毒值 | TIRx us（中位数） | 原版 us | TIRx/原版 |

## 0.12 本地"改动同步说明"之后：正确性已经通过，切到 main 核对 `.o`，然后跑 perf

**结论**

- 同步说明里要上游接收的 1–3 项，main 里都有了（#36，main `23abbe5`），不用照 `tested-fix.diff` 重建。
  - 第 1 项：`BuildHexagon` 里的顺序和本地一样，先解析 `llvm-options`，再保存并应用 scoped 选项。只有注释措辞不同，main 的注释还更正了上游状态（见 0.10 节）。
  - 第 2、3 项：main 检查的是同样两件事，一是首编的 `llvm-options` 盖不掉 scoped 选项，二是退出作用域后恢复成 `llvm-options` 的值。写法不同：main 没有加 `test_basic.py` 那两项，检查都在 `test_machine_verifier.py` 里，每次编译起一个新进程，所以总能覆盖首编。本地是比较汇编是否逐位相同；main 是用机器码校验器判断 pass 开没开，负对照保证这个判断有效。新加的两项只用 L1，因为顺序问题和内核无关。
  - 4–7 项照你们的建议不合入。
  - 你们建议的语义就是 main 现在的语义：Hexagon 编译期间 scoped 选项优先，退出后恢复成 `llvm-options` 的值，写在 `codegen_hexagon.cc` 的注释里。"首编的 `llvm-options` 定下整个进程的基线"这一点没改。
- 真机结果：P1–P4 clean 全部 OK，毒值全部 FAIL，nb=511 回退 OK。这是 FA prefill 的正确性第一次全部通过。
- `.o` 的 SHA-256：`tirx_1.o`（1.3 KB 的小模块）和云端一样。`tirx_0.o` 不一样，本地是 `8d3b0597…d278d853`，云端是 `b795e00f…dbfd2e5b`。正确性是用本地那份测的，所以以后以本地的这两个哈希为准。
  - **更正（0.14 节）**：这里原来说差别最可能来自 Z3，不对。两个哈希是两套内核：本地那份是 skel 用的 57 个内核（651 868 字节）；云端那份是第 2 节旧脚本只编的 4 个 FA（159 968 字节，原来写的"160 KB"也是它）。同一套 4 个内核，本地（Z3 关）也编出 `b795e00f…`，和云端（编进了 Z3）一样。

**下一步**

1. tvm-tirx 切到 main（`23abbe5` 或更新），撤掉 1–3 项的本地改动。4–6 项不进构建，可以留着。第 7 项是本机 GCC 9 链接要的，也留着。0.10 节第 1 步说 `git status` 要干净，指的是不能有改代码生成的补丁，这几项不算。
2. 重编 tvm-tirx，然后跑测试：`test_machine_verifier.py` 必须是 `5 passed`；整个 `tests/python/backend/hexagon/codegen` 是 `9 passed, 3 skipped`。本地之前的 `15 passed` 里有 `tested-fix.diff` 加的测试，撤掉以后数目会变。
3. 按第 2 节重新生成 `.o`，必须和这次通过的那份逐位相同：`tirx_0.o` = `8d3b0597…d278d853`，`tirx_1.o` = `274eadbb…cc24f01f`。不同就停下，带回两个哈希和 `git status`。
4. 相同的话，这次的正确性结论对 main 也成立。host 库和 skel 用这次通过正确性的那一对，不用重编。直接按第 5 节跑 perf，按第 7 节的表带回来。

## 0.11 本地第二份报告"首次 build 的 scoped 规避被 legacy 解析覆盖"之后：顺序已改，第六轮照 0.10 节

**结论**

报告是对的，两处都在云端复现了，已经按报告的建议修好。第六轮的输入还是 0.10 节那一套，只是 tvm-tirx 要用包含本节修正的 main，`test_machine_verifier.py` 的期望变成 `5 passed`。第 2 节编出来的 `.o` 不受这次修改影响，SHA-256 还是 0.10 节给的那两个，云端用本节的代码重编核对过。

**云端复现**（每种情况一个新进程，先编一次 L1，再在 `BuildHexagon` 之外把同一份 IR 编一次）

- target 的 `llvm-options` 带 `-disable-handle-qfp=false`：修之前，第一次编译就被校验器中止，说明这次 pass 又开了。
- 带 `-disable-handle-qfp=true`：修之前，`BuildHexagon` 本身没问题，但它退出作用域时恢复的是解析 `llvm-options` 之前的默认值，所以之后在外面再编，pass 又开了。
- 修之后：两种写法下 `BuildHexagon` 都关着 pass；编完以后恢复成 `llvm-options` 里写的值（写 `false` 的在外面开着，写 `true` 的在外面关着）。不带这个选项时，在外面编仍然报 `Using an undefined physical register`，说明负对照还有效。

**这一轮仓库里改了什么**

- `codegen_hexagon.cc`：`BuildHexagon` 先解析 target 的 `llvm-options`（每个进程一次），再保存并应用 scoped 选项。语义是：Hexagon 编译期间 scoped 选项优先；编译结束后，恢复成 `llvm-options` 解析之后的值。
- `test_machine_verifier.py` 从 3 项变成 5 项。新加的两项对应上面两种情况，修复前失败、修复后通过。负对照原来是用 `-disable-handle-qfp=false` 把 pass 打开，修复后这条路走不通了，现在改成在 `BuildHexagon` 之外重编同一份 IR。
- 思路和本地补丁一样，但云端看不到 `tested-fix.diff`，代码和测试是重写的。本地不要再打那个补丁，以 main 为准。报告里提议加在 `test_basic.py` 的检查，云端放进了 `test_machine_verifier.py`。

## 0.10 本地报告"LLVM 23 的 QFloat 溢出修补 pass 覆盖活跃 HVX 寄存器"之后：根因是 LLVM 的 bug，换成套新输入再测

**结论**

报告是对的。这是 LLVM 23 的 bug，不是 TIRx 违反了约定，第一轮到第五轮团队内核算错，主因都是它。0.9 节的两条诊断里，mask 的 -inf 是真问题，但只解释得了 L8；HMX 前缺屏障那一条没有证据。更正见下面。

**云端核对过的事实**

- 这个 pass（`HexagonPostRAHandleQFP.cpp`）是 LLVM 23.1 新加的，22.x 没有。它在寄存器分配以后处理溢出到栈上的 qf32/qf16 值，要用一个全零向量。挑寄存器的 `findAllocatableReg` 直接 `return Hexagon::V30`，不看 V30 里是不是活值。V30 也没有被保留，寄存器分配器可以把活值放在里面。23.1.0 到 23.1.8 都是这样。上游已经有这个 issue（llvm/llvm-project#237215），main 上用"保留 V30"的办法修了（#243763，2026-11-23 合并），但还没有进任何 23.1.x 版本。
- 用 LLVM 自带的机器码校验（`-verify-machineinstrs`）重编了真机上那批 `.o` 的代码（2331ba1，第三轮和第五轮上机的都是它）。阶梯 L1–L8 加 P1–P4，一共 12 个构建：
  - 真机上算错的 10 个（L1–L5、L7、P1–P4），全都在这个 pass 之后报 `Using an undefined physical register`。被覆盖的 V30 里放的是真值：算出来的浮点值（qf32 转回 IEEE 的结果），或者广播常数。比如 P4 报错的是求最大值的 `V6_vmax_sf`，V30 里原来是一个广播常数，被换成了 0。
  - 真机上通过的 L6 也报错，但每一处 V30 里放的都是全零向量（一个 `V6_vd0` 溢出到栈上又取回来）。pass 写进去的也是零，值没有变。
  - 真机上算错的 L8 校验是干净的。它的 NMSE 0.0255 和"一半的 -inf 被当成 0"的估算 0.026 吻合，是 mask 的问题，#34 已经修了。
- 用现在 main 的代码（已含 #34）编，12 个里有 11 个报错，只有 L6 干净。被覆盖的都是非零值（广播常数、刚 load 进来的向量），L8 也在里面。所以只带 0.9 节的输入去测，照样会错。
- 关掉这个 pass（`-disable-handle-qfp`）以后，两套代码各 12 个构建全部通过校验。
- 本地报告里 sim 的数也对得上：6 线程 NMSE 0.345，1 线程关流水线 0.018；关掉 pass 后 8.9e-8，和对照逐位相同。

**0.9 节诊断的更正**

- mask 的 -inf：成立，只影响 L8 这种 mask 里有 -inf 的构建。修正保留。
- HMX 前缺内存屏障：没有证据。sim 里 DMA 和 HMX 是同步执行的，照样算错；V30 被覆盖已经能解释每一个算错的构建。`tirx_hexagon_hmx_push` 里的 `syncht` 先保留，它不影响正确性。如果 perf 明显比原版慢，照实带回数字，以后再单独评估要不要去掉。
- 0.9 节拿来佐证屏障的现象（第一个 NaN 在 head 0 的前几个 token，L1 0.81、L2–L5 0.002），现在看都是 V30 被覆盖的结果，不能说明屏障有问题。

**这一轮仓库里改了什么**（一处 C++，没有新开关）

- `src/backend/hexagon/codegen/llvm/codegen_hexagon.cc`：用 LLVM 23.x 编 Hexagon 时，默认加 `-disable-handle-qfp`。和本地临时补丁是同一个选项，只在这次编译的范围内生效。这是 C++ 改动，tvm-tirx 必须重新编译。
- 新测试 `tests/python/backend/hexagon/codegen/test_machine_verifier.py`：每次起一个新的子进程，用 `-verify-machineinstrs` 编 L1（6 线程）和 L8（1 线程），都必须通过；再在 `BuildHexagon` 之外把 L1 的 IR 编一次（pass 开着），必须报错。0.11 节又加了两项。
- 第 2 节的编译脚本改成带 `-verify-machineinstrs`，直接校验要上机的那批 `.o`。加不加这个选项，`.o` 逐字节相同，云端核对过。
- 代价：关掉 pass 以后，溢出到栈上的 qf 值不再先转成 IEEE，v79 寄存器里的扩展位会丢。LLVM 源码里的说明是这只损失精度，但上游另有一个 issue（llvm/llvm-project#204825）说 qf32 值溢出时会被悄悄改坏，这个 pass 要解决的正是这件事。P1–P4 里这样的溢出各有十几到二十几处。默认选项下（软件流水线开着），本地 sim 关掉 pass 后和对照逐位相同。不要在本地关软件流水线。第六轮如果出现非有限值或者误差变大，先怀疑这一条，照第 6 步带回数据。

**修正后的输入（第六轮）**

1. 撤掉本地的临时补丁（`codegen_hexagon.cc` 里加的 `-disable-handle-qfp`），tvm-tirx 换成包含本节修正的 main。`git status` 里不能有本地改动。
2. 重新编译 tvm-tirx。这次改的是 C++，只换 Python 文件不够。编完跑：

   ```bash
   python -m pytest -q tests/python/backend/hexagon/codegen/test_machine_verifier.py
   ```

   必须是 `5 passed`（0.11 节加了两项）。有 skip 或 fail 就停下，说明编出来的 tvm-tirx 不对。
3. 按第 2 节重新生成 P1–P4 的 `.o`，第 2 节的核对要全部通过。记下每个 `.o` 的 SHA-256。云端用 mlc-llvm-static 23.1.1 编出来的是 `tirx_0.o` = `b795e00f…dbfd2e5b`，`tirx_1.o` = `274eadbb…cc24f01f`。如果不一样，不用停，带回来就行，LLVM 的构建不同也会不一样。
4. shim 和 skel 照 0.9 节第 2–4 步做：十个文件逐个 `cmp`，核对 `syncht` 计数。
5. 然后按第 4 节跑 clean → 毒值 → 回退。四个形状 clean 都通过以后，再按第 5 节跑 perf，按第 7 节的表带回来。
6. 如果还是 FAIL：不二分、不加探针、不在本地改。带回第 7 节的表、完整日志、每个 `.o` 的 SHA-256，以及接线补丁的快照（`git add -N . && git diff HEAD`）。

**本地报告里的四个问题**

1. 是 pass 的 bug，不是 TIRx 违反约定。没有"V30 留给编译器"这种约定，寄存器分配器可以用 V30；LLVM 自己的校验器也判这段机器码非法。
2. 关掉软件流水线以后换了个地方坏，是因为这个 pass 完全不看活跃性。寄存器分配一变，V30 里放的活值就跟着变，坏的位置也就变了。
3. 关掉软件流水线、再关掉 pass，还出非有限值：原因还没查清。关掉 pass 以后 qf 值会原样溢出（L8 关流水线后在 exp 多项式里有 4 处），按 LLVM 的说明只损精度，不该出 inf/NaN。生产配置不关流水线，不受这一条影响。如果手上已经有那次的构建参数、函数名和第一个非有限值的位置，附在下一份报告里就行，不用为此再跑。
4. 不用再提最小复现：上游已经有同一个 issue（llvm/llvm-project#237215），main 上修好了，只是没进 23.1.x。云端用官方 23.1.1 的 `llc` 核对过，TIRx 吐出的 L1 的 IR 原样就能复现。本地不用做。

## 0.9 第五轮（报告里的 checkout 是 84210c6，但 `.o` 和 shim 是旧的）之后：两处修正，换成套新输入再测

> 第六轮的输入以 0.10 节为准。本节第 1 条诊断（HMX 前缺屏障）没有证据，第 2 条（mask 的 -inf）只解释得了 L8，见 0.10 节的更正。两处修改都保留。

**第五轮实际测的是什么**

- 报告第 7 节写明了：`.o` 没有重新生成，编进 skel 的两个 shim 还是没有 barrier `syncht` 的旧版。所以 #31、#32 的运行时改动这一轮没有上机，TIRx 的输入和第三轮（#30）一样。
- 结果也和第三轮是同一个样子：团队内核算错，第一个 NaN 都在 head 0 的前几个 token、d=0 的位置（P2 是第 3 个 token，P3 是第 1、5 个，第三轮的 L7 是第 7 个）。
- 第五轮证明了三件事：成套重编以后 session 能起；门和分派是对的（毒值让首项变成 NaN，两个不匹配的形状回退原版并通过）；同一套产物里原版 FA 是对的。所以这一轮先查 kernel 和 runtime，在里面找到了下面两个问题。接线这边，报告里的现象没有指向具体哪一项；如果第六轮还错，就逐项审接线补丁（见本节最后）。

**云端查到的两个问题**

1. **团队把 VTCM 里的数据交给 HMX 时，中间没有内存屏障。**
   - 在 Hexagon 上，clang 把 barrier 里的 acquire/release 原子操作编成普通的 load/store 和 LL/SC，不发任何屏障指令（交叉编译后反汇编核对过）。原版 `work_queue_run` 汇合处有一个 `atomic_thread_fence`，会编出一条 `barrier` 指令。
   - HVX 手册说 HVX 和标量核遵守同一个顺序一致的内存模型，但这句话不包括 HMX。HMX 是自己从 VTCM 读 tile 的。
   - 在我们的流水线里，leader 过了 barrier 马上就推 HMX job。HMX 最先算的那块输出 tile，读的正好是 leader 刚写完的数据：head 0 前 32 行的 P tile，和 K 转置的第 0 块。这和下面几件事都对得上：第一个 NaN 都在 head 0 的前几个 token；第三轮里 L1（只有一个行 tile）的 NMSE 是 0.81，L2–L5 只有 0.002，单线程的 L6 能通过。
   - harness 一次只放一个 worker 跑，所以抓不到这一类问题。
2. **mask 里的 -inf 直接进了 qf32。**
   - test-backend-ops 的 mask 里有成块的 -inf（每块 64 行 × 128 个 key，一半是 -inf、一半是 0）：P1、P4 各 409 块，P2 51 块，P3 204 块，大约 8%–9% 的元素是 -inf，九成以上的行都有。L1–L6 的形状太小，一块都没有。
   - 我们把 f16 的 mask 扩成 f32 时用的乘法（`Wsf_vmpy_VhfVhf`），被 LLVM 编成了 qf32 乘法加一次转换（反汇编里是 `v13:12.qf32 = vmpy(v5.hf,v14.hf)`），而 qf32 没有无穷大。原版在对 mask 做任何浮点运算之前，先把 -inf（0xFC00）换成 -65504（0xFBFF），见 `flash-attn-ops.c` 里的 `Q6_Q_vcmp_eq_VhVh` 和 `Q6_V_vmux_QVV`。
   - 第三轮的 L8（单线程，有 -inf）NMSE 是 0.0255。用 numpy 估算，"一半的 -inf 被当成 0"会得到 0.026，两者吻合。
   - harness 按 IEEE 做这次扩宽，所以也看不到这一条。

**这一轮仓库里改了什么**（kernel 和 runtime 各一处，没有新开关）

- kernel：mask 的每个向量先把 -inf 换成 -65504，再扩成 f32，和原版的做法一样。`.o` 会因此改变，必须重新生成。
- `tirx_hexagon_hmx.c`：`tirx_hexagon_hmx_push` 在把 job 交给 HMX 之前，先执行一次 `syncht`，让本线程刚写进 VTCM 的 HVX store 先落地。单线程的内核（比如 L8）没有 barrier，就靠这一处。团队里其他 worker 的 store，由 barrier 入口的 `syncht`（#31 加的，默认就开）排空。
- 默认构建不需要任何新宏：不要定义 `TIRX_HEXAGON_BARRIER_NO_SYNCHT`，也不要定义 `TIRX_HEXAGON_HMX_SYNCHT`。原来就要的 `-DTIRX_HEXAGON_HMX_ASM`，以及给 FARF 用的 `TIRX_HEXAGON_FAIL_HOOK`，照旧。
- 代价：`syncht` 要等本线程自己发出的访存全部完成。每个 KV 块有 3 次 barrier、2 次 push。如果 perf 明显比原版慢，照实带回数字，不要在本地去掉它。

**修正后的输入（第六轮）**

1. tvm-tirx 用包含本节修正的 main。按第 2 节重新生成 P1–P4 的 `.o`，第 2 节的核对要全部通过，包括新加的那一项 `mask -inf 修正 True`。记下每个 `.o` 的 SHA-256，应该和第五轮的都不一样。
2. 把 tvm-tirx 里 `src/backend/hexagon/runtime/` 下的十个文件全部换成这个 main 的版本：`tirx_hexagon_{dma,hmx,parallel,vtcm}.{c,h}`、`tirx_hexagon_llamacpp.c`、`tirx_hexagon_fail.h`。换完逐个 `cmp`，必须和仓库里的文件逐字节相同。
3. 构建和部署的方法和第五轮一样，这一轮已经证明它能起 session。clean、native、poison 三个变体照旧，只用现有的开关。
4. 编完先核对 skel 里确实是新 shim（用构建目录里没 strip 的 skel；没有 `llvm-objdump` 的话，用 SDK 里的 `hexagon-llvm-objdump`）：

   ```bash
   for f in tirx_hexagon_hmx_push TVMBackendParallelBarrier; do
     echo "$f $(llvm-objdump -d --no-show-raw-insn --mcpu=hexagonv73 \
       --disassemble-symbols=$f libggml-htp-v79.so | grep -c syncht)"
   done
   ```

   两个函数的计数都应该至少是 1。第五轮的 skel 两个都是 0。
5. 然后按第 4 节跑 clean → 毒值 → 回退。四个形状 clean 都通过以后，再按第 5 节跑 perf，按第 7 节的表带回来。

**如果第六轮还是 FAIL**：不用二分，也不用加探针。带回第 7 节的表和完整日志，再附上接线补丁的快照（`git add -N . && git diff HEAD`），我在云端对照第 3 节逐项核对。

## 0.8 第四轮（2ff5dd5）之后：新编的 skel 起不了 session，先查构建，不查内核

**结论（云端能核对的部分）**

- 0.7 节猜的"别的进程占着 VTCM"被这一轮排除了：新旧 skel 交替跑，旧的每次都能起，所以差别在 skel 本身，不在设备状态。
- skel 是加载成功的。宿主端 `failed to start session` 这一行是 `htp_iface_start` 返回以后才打的；加载失败报的是另一行 `failed to open session : uri ...`。所以问题不是"加载不了"，而是 skel 里的 `htp_iface_start` 自己返回了 `AEE_ENOMEMORY`：DSP 侧编译时 `AEE_EOFFSET` 就是 0x80000400，DSP 代码里写的 `AEE_ENOMEMORY` 字面值就是 0x80000402。
- 上游 master 的 `htp/main.c` 里，`htp_iface_start` 直接返回这个值的有下面四处，每处都先打一行 `FARF(ERROR)`（你那份版本不同的话，以实际代码为准）：

  | 日志里的那一行 | 是什么失败了 |
  |---|---|
  | `Queue import failed with 0x80000402` | `dspqueue_import` |
  | `Unable to allocate unified block of size N` | session 的整块内存（`memalign`）：`htp_context`、主线程栈 32 KB、每个 HVX worker 16 KB 栈、DMA/HMX 队列。N 由 skel 里编进去的结构体大小和栈大小常量决定 |
  | `failed to allocate N bytes VTCM`，接着 `Unable to allocate VTCM` | `HAP_compute_res_acquire`：整块 VTCM 加 HMX，超时 1 秒 |
  | `Unable to create htp main thread: E` | `qurt_thread_create`。这里不管什么错都报成 ENOMEMORY，E 才是真正的原因 |

  另外，VTCM 拿到之后还有五次 `HAP_power_set`（app type、DCVS、HVX、HMX 时钟、HMX 上电），失败时原样返回 HAP 的错误码，前三次不打 FARF。日志里 `FARF(ALWAYS)` 打的 `Setting HMX clock`、`Powering HMX on` 可以当进度标记：看到它们，就说明 VTCM 和前三次电源设置都过了。

  所以**这一轮最需要的就是 FARF 日志**。session 起不来的时候 skel 已经加载、FARF 已经能打，不需要先起 session。按 0.7 节放 `test-backend-ops.farf`，用一个起不来的新 skel 跑一次即可。
- SWIV 不是工具链或签名的变化。它是 llama.cpp 自己的 post-build 步骤：`htp/CMakeLists.txt` 链接完调用 `htp-swiv.py`，在文件末尾追加一个 16 字节的 section，类型 0xD3574956（SHT_LOUSER 加上 ASCII "SWIV"），内容是所有 LOAD 段的 CRC32。llama.cpp 引入它的 PR 说明里写的是 IQ10 平台需要。这个 section 紧跟在节表后面，新文件前面变长了，它的位置自然跟着变，不是原因。
- 所以 R2 的数字不用因为 SWIV 复核。R2 的 skel 能起 session、能算，那些数就是那几个 skel 的真实测量。把它们和哈希留着当参照。
- TIRx 这边的输入没变。#30 到 #32 只改了文档和两个 shim 里的 `syncht`（定义 `-DTIRX_HEXAGON_BARRIER_NO_SYNCHT`、不定义 `TIRX_HEXAGON_HMX_SYNCHT` 时，编出来和 #30 一样），flash attention 的代码生成没动。只要 tvm-tirx 环境没重装，今天生成的 L1 `.o` 应该和 12-15 的逐字节相同。所以新 skel 多出来的约 4.7 KB 代码和 4 个 GOT 项（ELF32 每项 4 字节），来自 llama.cpp 这一侧的源码或构建配置。"ELF 头多 0x20"如果指的是程序头表，那就是多了一个程序头（ELF32 每个 0x20 字节）。

**最可能的两个原因，先各花一分钟查**

1. 第二轮试过 debug 构建（就是在 `ssm-conv.c:2143` 编不过的那次）。`GGML_HEXAGON_HTP_DEBUG` 和 `GGML_HEXAGON_HTP_BUILD_TYPE` 都是 CMake 缓存变量：用 `-D` 设过一次，之后在同一个构建目录里会一直生效，命令不变也一样。

   ```bash
   grep -E 'GGML_HEXAGON_HTP_(DEBUG|BUILD_TYPE)' build-snapdragon/CMakeCache.txt
   grep -E 'CMAKE_BUILD_TYPE|HEXAGON_HTP_DEBUG' \
     build-snapdragon/ggml/src/ggml-hexagon/htp-v79-prefix/src/htp-v79-build/CMakeCache.txt
   # debug 构建会把 FARF(HIGH) 的格式串编进 skel，release 没有：
   for f in /tmp/skels/l1p.so <新 skel>; do
     echo "$f $(strings -a "$f" | grep -c 'session %u started')"
   done
   ```

   新 skel 是 1、旧的是 0，就说明新 skel 是按 debug 选项编的。
2. 12-15 那次能用的构建之后，本地 llama.cpp 树改过什么：

   ```bash
   cd <llama.cpp>
   git status --short; git diff --stat; git stash list
   find ggml/src/ggml-hexagon -type f -newer /tmp/skels/l1p.so
   ```

**对比新旧 skel（只带回不同的部分）**

```bash
for f in old.so new.so; do
  xxd -l 64 "$f" > "$f.head.txt"
  readelf -hlSdW "$f" > "$f.elf.txt"
  readelf -sW "$f" | awk '$3 > 0 {print $8, $3, $4}' | sort > "$f.sym.txt"
  strings -a -n 8 "$f" | sort -u > "$f.str.txt"
done
for k in head elf sym str; do diff "old.so.$k.txt" "new.so.$k.txt"; done
```

重点看三样：

- 多出来的程序头是什么类型：`TLS`、`GNU_EH_FRAME`、`NOTE`，还是又一个 `LOAD`。TIRx 的 DMA shim 从 #1 起就有一个 `static __thread`，所以 TIRx 的 skel 本来就该有 `TLS` 段。如果旧 skel 没有、新的有，说明两次链进去的 shim 不一样。
- 哪些符号变大了或者是新的，多了哪些字符串（调试打印会直接露出来）。
- `xxd` 的前 64 字节：`htp-swiv.py` 会原样写回 `e_ident`（读过脚本）。如果旧文件的 EI_PAD 全是 0、新文件不是，就要查链接之后还有什么步骤改过这个文件。

**干净重建，作为构建基线**

基线就是 llama.cpp 的官方流程（`docs/backend/snapdragon/README.md`）：镜像 `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`，`cp docs/backend/snapdragon/CMakeUserPresets.json .`，`cmake --preset arm64-android-snapdragon-release -B <目录>`，`cmake --build <目录>`。原版 skel `f3a7c772` 就是这样编出来的，能起 session。在这个基础上：

1. 把本地的 TIRx 接线存成一个补丁，新文件也算上：`git add -N . && git diff HEAD > /tmp/tirx-llamacpp.patch`。先通读一遍，删掉调试代码。
2. 开一个干净的工作树：`git worktree add /tmp/lc-base HEAD`。
3. 原版基线：在 `/tmp/lc-base` 里用全新的目录构建，并且显式关掉调试：`-DGGML_HEXAGON_HTP_DEBUG=OFF -DGGML_HEXAGON_HTP_BUILD_TYPE=Release`。把这一对 host lib 和 skel 部署上去，跑一个原版 op（例如 `-o ADD`），必须能起 session。记下 skel 的哈希；如果正好等于 `f3a7c772`，就说明工具链和环境都没问题。
4. TIRx 基线：`git -C /tmp/lc-base apply /tmp/tirx-llamacpp.patch`，再换一个全新目录、用同样的显式选项构建，只放 L1 一个内核。TIRx 的 `.o` 要作为 target 的源文件或依赖加进去；如果只写在链接选项里，换了 `.o` 不会触发重新链接。部署这一对，跑 L1。
5. 第 3 步能起、第 4 步起不来：问题在补丁里。把补丁分三次加：只加 shim（不接 gate，不放内核），再加 gate，再加 L1 的 `.o`。哪一步开始起不来就是哪一步。每次带回 `readelf -lW` 的程序头和日志里那一行 FARF。
6. 第 4 步能起：原来的构建目录有残留。以后每轮都按这个流程，在全新目录里构建。

**这一轮带回来**

1. 用一个起不来的新 skel 跑一次时，`adb logcat -s adsprpc` 里的那几行，最要紧的是上面表里的那行 FARF。
2. 两个 `CMakeCache.txt` 的 grep 结果，以及 `strings` 的计数。
3. `git status`、`git diff --stat` 和 `find -newer` 的输出。
4. 新旧 skel 对比里不同的部分。
5. 干净重建第 3、4 步的结果和 skel 哈希。

**已知缺口**：`test_flash_attn_device_ladder_is_clean` 只跑 L1–L6。L7/L8 的 hs·kv·nb 是 2^29，Python harness 要跑几个小时，所以云端对 L7/L8 只核对了能编、VTCM 放得下（5.76 MiB）。要补的话，可以加一个缩小的 hs=256 用例，保留 G=6 和分块结构。

## 0.7 第三轮复测（97f8ffb）之后：session 起不来（0x80000402）不是 #31 的代码造成的

**结论**

- `0x80000402` 是 DSP 侧的 `AEE_ENOMEMORY`：DSP 侧错误码的基数是 0x80000400，ENOMEMORY 是 +2。报这个错的是 llama.cpp 的 `htp_iface_start`，它只在三处返回 ENOMEMORY：
  - 给 session 申请那块内存（`memalign`）；
  - 申请 VTCM（`HAP_compute_res_acquire`，有超时）；
  - 创建主线程。

  skel 加载失败（缺符号之类）报的是别的码，例如 0x80000406（UNABLETOLOAD）。
- 我把 #30 和 #31 的 `tirx_hexagon_parallel.c` 都交叉编译成 Hexagon 目标码对比过：符号表、未定义符号、各段大小完全一样，唯一的差别是 barrier 里多一条 `syncht`。session 启动时这段代码根本不会执行，所以 #31 不可能让 session 起不来。
- 最可能的原因是设备上有别的东西占着 VTCM，比如后台栈，或者上一个崩掉、还没清理完的进程，新 session 在超时之内拿不到 8 MB VTCM。第二轮"只重编一个 obj 就起不了 session"报的也是 0x80000402，同样是 ENOMEMORY，很可能也是这个原因，而不是 LTO。不过整棵重编仍然是稳妥做法。

**打开 DSP 日志**

这台机器上看不到 FARF，很可能是没打开运行时开关。

- 在 `libggml-htp-v79.so` 所在的目录（它必须在 `ADSP_LIBRARY_PATH` 里）放一个文件 `test-backend-ops.farf`，内容写 `0x1f`，然后用 `adb logcat -s adsprpc` 看。
- `FARF(ERROR)` 默认就编进去，不需要 debug 构建。VTCM 申请失败时会打印 `failed to allocate ... VTCM`。
- 以后要从 shim 里打调试信息，用 `FARF(ERROR, ...)`，不要用 `FARF(HIGH)`：HIGH 默认会被编掉，而打开 debug 构建又会在 `ssm-conv.c` 编不过。
- 不要再往 `0x00700000` 写东西，那是 QuRT 自己用的区域，写了进程就会崩。

**复测步骤**

1. 跑之前确认没有别的进程占着 DSP：`adb shell ps -A | grep -iE 'llama|test-backend|ggml'`，后台栈先停掉。
2. 按 #30 → #31 → #30 → #31 的顺序各跑一次 L1，每次之间等几秒。
   - 如果失败跟着 skel 走、而不是跟着顺序走，把 `adsprpc` 日志里 session 启动那一段带回来。
3. session 能起来之后，再按 0.6 节对 barrier 的 `syncht` 做 A/B（`-DTIRX_HEXAGON_BARRIER_NO_SYNCHT`）。

**这一轮仓库里改了什么**

- HMX job 之后的 `syncht` 默认去掉了，要定义 `-DTIRX_HEXAGON_HMX_SYNCHT` 才打开。原因是第三轮复测查实了：你那份 llama.cpp 的 `hmx_queue_process` 本来就会做这一步。所以 0.6 节里的 `TIRX_HEXAGON_HMX_NO_SYNCHT` 已经不需要了。
- barrier 前的 `syncht` 保留。它仍然只是假设，等 A/B 结果。

**澄清**：`run_task` 没有丢东西。worker 号 `i` 原样作为 `task_id` 传给 kernel 的 lambda，线程数在 `env.num_task` 里。barrier 只计数，用不到线程号，也用不到 `th->tid`。

## 0.6 第三轮（2331ba1）之后：先查团队（workers>1）

第三轮的结论：L1 在 `workers=6` 下就 FAIL，L6（`workers=1`）通过，所以问题出在"团队真的并行跑"上。另外有两点要说明：

- harness 里的团队是**顺序执行**的：一次只放一个 worker 跑到 barrier。它的 happens-before 检查能抓到 kernel 自己的数据竞争，但抓不到运行时层面的内存可见性问题。所以 `workers>1` 的内核，harness 说 CLEAN 只代表"按顺序跑是对的"，必须上机再验。
- L8（单线程、大尺寸）还有 0.025 的误差，是另一个问题，这一轮先不管。

**这一轮仓库里改了运行时**（kernel 没改）：

- `tirx_hexagon_parallel.c`：每个线程进 barrier 前先执行 `syncht`，把自己还没落地的 store 排空，包括写进 VTCM 的 HVX store。
- `tirx_hexagon_hmx.c`：每个 HMX job 跑完执行一次 `syncht`。llama.cpp master 的 `hmx_queue_process` 本来就这么做，旧版本没有。

这两处都只是假设，还没在手机上证明。需要时可以分别用 `-DTIRX_HEXAGON_BARRIER_NO_SYNCHT`、`-DTIRX_HEXAGON_HMX_NO_SYNCHT` 关掉，做 A/B 对照。（0.7 节更新：HMX 那一处已经默认去掉。）

**上机步骤：**

1. 先查你那份 llama.cpp 的 `htp/hmx-queue.c`：`hmx_queue_process` 里 `d->func(...)` 之后有没有 `asm volatile("syncht" ...)`。有还是没有，都带回来。
2. 用本 PR 的 `tirx_hexagon_parallel.c` 和 `tirx_hexagon_hmx.c` 重编 skel（skel 要整棵重编，见下面的"构建"），跑 L1、L5（都是 `workers=6`）和 L7。
3. 结果分两种：
   - **通过了**：用两个 `NO_SYNCHT` 宏各关一个，各跑一次 L1，看是哪一处起作用。
   - **还是 FAIL**：找线程数的门槛。用 `make_ggml_kernel(64, 1, 4, 256, 8, workers=w)` 生成 L1，`w` 取 2、3、4、5 各一个内核，各跑一次。
     - 如果 `w=2` 就 FAIL：是跨线程的可见性或顺序问题。
     - 如果只有 `w=6` FAIL：是 6 个 HVX 上下文全被团队占住，影响了 HMX 线程。

**构建上的修正**（第三轮报告指出的）：

- 生成时把文档里的 `make_ggml_kernel(*args, **options)` 改成 `make_ggml_kernel(hs, nh, g, kv, nb, **{"workers": workers, **options})`。不这样写，L6/L8 会因为 `workers` 传了两次而出错。
- 一次构建只生成一级的内核。skel 只链接 `tirx_0.o` 和 `tirx_1.o`，内核一多会多出第三个 object，而它不会被链接进去。
- 改了编译宏之后，按这个顺序做：
  1. 整棵重建一次，让 ExternalProject 重新 configure；
  2. 确认 `build.ninja` 里所有 `DEFINES` 都带上了新宏；
  3. 再删掉 `CMakeFiles/ggml-htp-v79.dir` 和 `.so`，然后 `ninja`。

  顺序弄反了，可能会出现宏没编进去、构建却显示成功的情况。

## 0.5 第二轮（d0fd39f）之后：先跑二分阶梯，别跑 P1–P4

第二轮的结论：K 步长核对通过，门也命中了，但真调用内核时 P1–P4 在设备上都 FAIL。同样的形状在 harness 里是 CLEAN。云端没找到单一的嫌疑：

- DMA 的步长、行数都在描述符的 16 位限制以内。
- VTCM 不够时 shim 会 abort，不会出 NaN。

所以**下一步在设备上二分**。每一级只比上一级多变一个因素。其中 L1–L6 在 harness 里都是 CLEAN 的，有测试 `test_flash_attn_device_ladder_is_clean`。

| 级 | 参数（hsk, nh, nr2, kv, nb, 选项） | 相对上一级变了什么 | `-p` 正则 |
| --- | --- | --- | --- |
| L1 | 64, 1, 4, 256, 8 | 只有 1 个行 tile，接近已经通过的 decode | `hsk=64,hsv=64,nh=1,nr23=\[4,1\],kv=256,nb=8,` |
| L2 | 64, 1, 4, 256, 64 | 一个 HMX job 里有多个行 tile | `hsk=64,hsv=64,nh=1,nr23=\[4,1\],kv=256,nb=64,` |
| L3 | 同 L2，`m_block=32` | 多个 query 块 | 同 L2（只换内核） |
| L4 | 64, 2, 4, 256, 64，`kv_view=False` | 2 个 KV head，紧挨着放 | `hsk=64,hsv=64,nh=2,nr23=\[4,1\],kv=256,nb=64,.*kv_view=0` |
| L5 | 64, 2, 4, 256, 64 | 2 个 KV head，KV cache 视图（步长 2*kv） | `hsk=64,hsv=64,nh=2,nr23=\[4,1\],kv=256,nb=64,.*kv_view=1` |
| L6 | 同 L5，`workers=1` | 单线程 | 同 L5 |
| L7 | 256, 1, 6, 4096, 512 | P2，但只有 1 个 KV head | `hsk=256,hsv=256,nh=1,nr23=\[6,1\],kv=4096,nb=512,` |
| L8 | 同 L7，`workers=1` | 单线程 | 同 L7 |

做法：

- 内核：`flash_attn.make_ggml_kernel(*args, **options)`，按 `flash_attn.DEVICE_LADDER` 逐个编，每个用自己的 global_symbol。
- eval 用例：`test_flash_attn_ext(hs, hs, nh, {nr2, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16, {0,1,2,3}, kv_view)`。
- 匹配门：L4 的 `nb[2]` 是 `kv*hs*2`，其余是 `2*kv*hs*2`。
- 同一个用例要对应不同内核时（L2/L3、L5/L6、L7/L8），每次只编进其中一个，分两次构建。

每一级都跑 clean 和毒值两项。clean FAIL 时把 test-backend-ops 打印的 ERR（NMSE）和第一个出错的下标带回来。第一个 FAIL 的那一级就指向对应的因素：

| 第一个 FAIL 的级 | 指向 |
| --- | --- |
| L1 | 链路本身 |
| L2 | 多行 tile 的 HMX job |
| L3 | 多个 query 块（块之间的状态、流水排空） |
| L4 | 多组 |
| L5 | 步长和接线 |
| L6 通过、L5 FAIL | 多线程 |
| L7 | 大尺寸（VTCM、大 job） |

几条澄清：

- **D（reference 丢掉 `kv_head_rows`）**：不成立。`reference` 本来就按 `K.shape[0] / kv_heads` 切 head，只取前 `nkv` 行（`Mask.shape[1]`）。现在它显式接收 `kv_head_rows`，形状不符会报错。
- **B（返回码变成了 ERR）**：test-backend-ops 打印的 ERR 是 dst 和 CPU 结果之间的 NMSE，跟返回码无关。ERR≈1.0 说明 dst 跟参考完全不相关，比如没写过或全是 0，这和调试桩不写 dst 的情况一致。这个信道本来就不能用来传返回码。
- **C（视图的 data 指针）**：ggml 视图的 `data = view_src->data + view_offs`。test-backend-ops 的 offset 是 0，所以 `k->data` 就是底层整块的起点。门里可以再加一条 `k->view_offs == 0`（或 `k->data == k->view_src->data`），不满足就回退。
- **E（调试桩造成的假通过）**：同意。clean 判定只认真调了内核的那次运行。毒值必须写非零、非原值的内容，例如在内核返回后把 dst 第一个元素写成 NaN。

## 1. 形状（`make_test_cases_perf()`；f16 K/V、单个广播 mask、无 sinks/ALiBi/softcap、`kv_view=1`）

| 名 | hsk=hsv | nh（KV head） | nr23 | Q head | kv | nb | `-p` 正则 | op_flops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | 128 | 8 | [4,1] | 32 | 4096 | 4096 | `hsk=128,hsv=128,nh=8,nr23=\[4,1\],kv=4096,nb=4096,` | 274.88 GFLOP |
| P2 | 256 | 4 | [6,1] | 24 | 4096 | 512 | `hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=4096,nb=512,` | 51.54 GFLOP |
| P3 | 256 | 4 | [6,1] | 24 | 16384 | 512 | `hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=16384,nb=512,` | 206.16 GFLOP |
| P4 | 64 | 8 | [8,1] | 64 | 4096 | 4096 | `hsk=64,hsv=64,nh=8,nr23=\[8,1\],kv=4096,nb=4096,` | 274.88 GFLOP |

`flash_attn.PREFILL_CASES` 里就是这张表。

## 2. 编内核，并且编完立刻核对

skel 链接的是本地 `generate_kernels.py` 里 `make_kernels()` 的一整套内核（57 个），不只有 FA。这个脚本只在本地，仓库里没有。下面在它的结果上替换 4 个 FA。

`kernels` 的键就是导出的符号名，FA 的是 `tirx_fa_prefill_p1` … `tirx_fa_prefill_p4`。键写错不会报错，只会多导出一个没人调的函数、少了该有的那个，所以替换前先断言键已经在表里。0.13 节以前，这里只编 4 个 FA，键还写成了 `tirx_fa_p1`，那样的 `.o` 链接不进 skel（见 0.14 节）。

```python
import importlib.util
import re
import tvm_tirx
import tvm_tirx.backend.hexagon.linker as linker
from tvm_tirx.backend.hexagon.kernels import flash_attn

GEN = "<本地 generate_kernels.py 的路径>"
spec = importlib.util.spec_from_file_location("generate_kernels", GEN)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
kernels = gen.make_kernels(workers=6)
print("内核数", len(kernels), "期望 57")
for name, (hs, nh, g, kv, nb) in flash_attn.PREFILL_CASES.items():
    key = f"tirx_fa_prefill_{name.lower()}"
    assert key in kernels, key  # 只替换，不新增
    k = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, workers=6)
    s = k.func.script()
    print(name, re.search(r"def flash_attn\(.*", s).group(0))
    print(name, "K stride", set(re.findall(r"address_of\(K\[\w+ \* (\d+)", s)), "期望", 2 * kv)
    print(name, "mask -inf 修正", "Vh_vsplat_R(64512)" in s, "期望 True")
    kernels[key] = k
# 0.10 节：带上 LLVM 的机器码校验。机器码有问题会直接中止；.o 和不带时逐字节相同。
target = dict(tvm_tirx.target.Target("qcom/sm8750").export())
target["llvm-options"] = ["-verify-machineinstrs"]
print(linker.export_objects(kernels, "out/fa_prefill", target=target))
```

必须看到：
- `内核数 57`。
- 签名里 `K: T.Tensor((nh*2*kv, hs), T.float16)`。例如 P2 是 `(32768, 256)`。
- `K stride {'<2*kv>'}`。P1、P2 是 8192，P3 是 32768，P4 是 8192。
- `mask -inf 修正 True`（0.9 节的 kernel 修正；是 False 说明用的还是旧代码）。
- 最后打印出两个 `.o` 的路径。如果进程中止，并且打印了 `*** Bad machine code`，说明 tvm-tirx 没有带着 0.10 节的修正重新编译。
- 默认参数（bc=64）下，`tirx_0.o` 是 651 868 字节，SHA-256 `8d3b0597…d278d853`；`tirx_1.o` 是 `274eadbb…cc24f01f`。这是本地在 main `01eff01`、LLVM 23.1.1 上实测的。

不对就停下，别上机，先查 tvm-tirx 的版本（要求 main 包含 0.9 节和 0.10 节的修正）和本地改动。
`.o` 进 skel 前要整棵重编：`rm -rf CMakeFiles/ggml-htp-v79.dir libggml-htp-v79.so && ninja`。只重编一个 obj 时见过 session 起不来（0x80000402）。按 0.7 节，这个码其实是 ENOMEMORY，更像是设备状态问题，不是 LTO。

## 3. 接线（全部满足才走 TIRx，否则回退原版）

- `q`：f32，`ne={hs, nb, nh*G, 1}`，连续。
- `k`、`v`：f16，`ne={hs, kv, nh, 1}`，`nb[1]=hs*2`，**`nb[2]==2*kv*hs*2`**。
- `mask`：f16，`ne={kv, nb, 1, 1}`，`nb[1]=kv*2`。`src[4]`（sinks）为 NULL。
- `op_params`：`scale==1/sqrtf(hs)`，`max_bias==0`，`logit_softcap==0`。
- `dst`：f32，`ne={hs, nh*G, nb, 1}`，连续。

传给内核的 DLTensor（静态形状，`byte_offset=0`）：

| 参数 | shape | data |
| --- | --- | --- |
| Q | `{nh*G*nb, hs}` | `q->data` |
| K | `{nh*2*kv, hs}` | `k->data` |
| V | `{nh*2*kv, hs}` | `v->data` |
| Mask | `{nb, kv}` | `mask->data` |
| Out | `{nb, nh*G*hs}` | `dst->data` |

第一次跑的时候，在调用前用 FARF 打印 `k/v` 的 `ne`、`nb`，以及每个 DLTensor 的 shape 和 data，对照上表。

## 4. 正确性

把 P1–P4 加进 `make_test_cases_eval()`。另外加一条小形状 `hs=64, nh=2, nr23=[4,1], kv=256, nb=64`：它在云端 harness 是 CLEAN 的，可以拿来直接对照。对每个形状做三项：
1. clean：`test-backend-ops test -b HTP0 -o FLASH_ATTN_EXT -p '<正则>'` 应该 OK。
2. 毒值：在 TIRx 分支里、内核返回之后把 `dst` 第一个元素写成 NaN，应该 FAIL。毒值靠编译宏打开（比如 `-DTIRX_FA_POISON`），换宏以后要删掉 skel 的构建目录重新配置。在旧目录里重跑 `cmake -DCMAKE_C_FLAGS=...`，缓存里的旧值会盖过新的，毒值不生效，结果测出 OK（0.13 那次第一遍就是这样）。删了目录以后 cmake 默认用 Unix Makefiles，没有 make 的话要加 `-G Ninja`。
3. 回退：把同参数改成 `nb=511`，应该 OK。

如果还是 FAIL，按下面的顺序二分：
- 先试 `nh=1`（单个 KV head）。OK 的话就是多 head 接线有问题，回第 3 节对照打印。
- 再试小形状。
- 每项的 OK/FAIL 都带回来。

## 5. 性能

TIRx 版和原版各跑：`test-backend-ops perf -b HTP0 -o FLASH_ATTN_EXT -p '<正则>'`，记下 `us/run` 和 `TFLOPS`。口径是 `2*heads*nb*(hsk+hsv)*kv`，不扣掉被 mask 的部分，两边一样。

原版已测（3 轮稳定，hmx-f16-pipe，nhvx 6）：

| 形状 | 原版 us | 原版 TFLOPS |
| --- | --- | --- |
| P1 | 64010 | 4.30 |
| P2 | 14488 | 3.56 |
| P3 | 54692 | 3.76 |
| P4 | 108146 | 2.55 |

原版的 Br/Bc 要在 `htp-kparams.cpp` 的 `htp_kparams_solve_flash_attn` 里加一行打印，打 `lp.Br` 和 `lp.Bc`。

TIRx 这边 Bc 固定 64，每块的情况如下：

| 形状 | 每块 query 数 | 堆叠行数 | K/V 流的遍数 |
| --- | --- | --- | --- |
| P1 | 820 | 3296 | 40 |
| P2 | 256 | 1536 | 8 |
| P3 | 256 | 1536 | 8 |
| P4 | 586 | 4704 | 56 |

## 6. HMX 上限（利用率的分母）：先不定

- `MUL_MAT f16 4096x512x14336` 测出 2.26 TFLOPS，不能当分母，原版 FA 自己都跑到 4.30 了。
- 原版 q4_0 prefill 用 2638 us，折算约 22.8 TOPS。它走的是 int8 W8A8，也不是 fp16 的分母。
- 公开资料里只有 v75 的数：数据放在 TCM 里时实测约 12 TFLOPS（arXiv 2509.23324），v79 没有公开数字。
- 打算写一个纯 HMX fp16 微基准来测真实峰值：tile 全放在 VTCM 里，不走 DMA。在它出来之前，只报 TFLOPS，不算利用率。

## 7. 带回来

每个形状一行：

| 形状 | 第 2 节核对 | clean | 毒值 | 回退 | TIRx us | 原版 us | TIRx/原版 | TIRx TFLOPS | 原版 TFLOPS | 原版 Br/Bc |

另外附上第 3 节的打印，以及 hwinfo 那行日志。测完把设备恢复成原版，关掉后台进程。
