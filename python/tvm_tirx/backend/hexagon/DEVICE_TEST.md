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

# hexagon-lite 上机测试文档

2026-12-08 初版，对应 main 的 c83b829。2026-12-11 按 2026-12-10 的真机复盘更新：加了验收口径、构建部署清单和逐算子记录格式，第 3 步的结果列按复盘回填，仓库里修了复盘发现的几处问题（见“2026-12-11 仓库里改了什么”）。结果列是用户在自己机器上测得、在复盘里报告的，**没有在云端或设备上重跑**。

## 目标和范围

这次上机要回答一件事：vinci-hit/tvm-tirx 的 main（提交 c83b829）在 SM8750 真机上编得出来、跑得起来、算得对吗。到现在为止，所有结论都来自 CPU 上的 harness（解释器、竞争检查、Z3 符号检查），1385 个测试通过，但没有任何代码在真机或 hexagon-sim 上跑过。

要测的东西：

- Hexagon 后端：HVX 指令表（`T.hvx`）、DMA / VTCM / 线程 / 屏障 / HMX 这几个 runtime shim。
- hexagon-lite 库和 main 上的算子内核，约 54 个 ggml-hexagon 算子（清单见“第 3 步”）。

要回答的四个问题：

1. 芯片参数和代码里的假设一致吗（6 个 HVX 线程、8 MB VTCM）？
2. 内核能在 DSP 上加载并跑完吗（不挂、不超时、不越界）？
3. 结果和参考一致吗（在 qf32 带来的误差之内）？
4. 顺带记一下耗时，和 llama.cpp 自己的同名算子比。不是这次的主要目标。

不在这次范围里：argsort / top_k（没进 main）、多设备拆分、VTCM 放不下的超长行。

## 验收口径（2026-12-10 复盘定的）

一个用例算“TIRx 跑通”，四条都要满足：

1. ggml 算子进了我们加的 TIRx 分支（形状、类型、参数、布局都精确匹配）；
2. 分支调的是预编译的 TIRx 内核，不是原版 HTP 实现；
3. 内核在 DSP 上跑完，经 FFI 返回 0；
4. `test-backend-ops` 和 CPU 参考比较通过。

不匹配的用例退回原版，所以 **`test-backend-ops` 整批 OK 什么也证明不了**：ADD 的 119/119 里只有匹配的那个形状是 TIRx 算的。证明分支命中只认“双证”：

- **毒值**：在精确匹配门之后（或 FFI 调用返回之后）把输出写成毒值，指定用例必须 FAIL，其它用例不受影响；
- **clean**：去掉毒值，同一个用例 OK。

毒值放在 op 入口（比如 `op_cpy` 开头直接写毒值返回）只证明 handler 被调到，不证明 TIRx 内核被调到，不算。共享 helper 的毒值也不能替别的算子作证（MUL、DIV 要有自己的）。另外每个分支都要有一个**不匹配**的用例，证明它仍走原版并且通过。

FARF 日志在当前设备通路上读不到，不能拿“日志里没有”当“没派发”。

**上机之前先过真实形状（2026-12-11 加）。** 内核在 harness 的小形状上全绿，不代表模型的形状起得来：VTCM 只有 8 MiB，随张量某一维增长的缓冲区在小形状上看不出来。`tests/python/backend/hexagon/lite/test_perf_shapes.py` 把每个内核按 `test-backend-ops perf` 的真实形状（llama.cpp `make_test_cases_perf()`）建一遍，查 VTCM 预算，不需要设备；直接运行这个文件会打印整张表。一个算子要上机，它在这张表里对应的用例必须是 fits；标着 xfail 的是已知放不下的，标着 skip 的是内核还表达不了的形状，都不要拿去测。

## 构建和部署清单

每次改了内核、分支或 shim，按这个顺序做，缺一步就是在测旧产物：

1. 生成内核目标文件（`export_objects`，见第 1 步），记下内核个数、`.o` 个数和 `workers`。`.o` 不止一个时全部都要链。
2. **单独重建 DSP skel**：它是 llama.cpp 构建里一个独立的 ExternalProject，主 ninja 不会因为 `.o` 变了重链它。到 DSP 子构建目录强制重链。
3. 看真实退出码。管道（`| tee`、`| tail`）会吃掉前面命令的失败；用 `set -o pipefail` 或单独检查 `$?`，不能只看后台任务的 exit=0。
4. host 库和 DSP skel **成套**推到手机。只推一边会出现 host 和 DSP 版本不一致。
5. DSP 会话报 `failed to open session 0x80000406` 时，是 skel 的加载路径不对，不是内核的问题。
6. 记录 tvm-tirx 和 llama.cpp 的提交号（加上未提交改动的说明）、`.so` 的哈希。
7. 测完按约定停掉手机上的测试进程和业务栈（省电），并核对状态：看有没有残留进程，不只是“没再发起新任务”。

## 逐算子记录格式

每个算子一行，可以审计：

| 字段 | 例子 |
| --- | --- |
| 版本 | tvm-tirx 提交号、llama.cpp 提交号、skel 哈希 |
| 设备 | 序列号、`hwinfo` 行 |
| 用例 | `test-backend-ops` 打印的完整参数（`type=...,ne=[...]` 等） |
| 内核 | 导出符号、形状、`workers` |
| 毒值 | 放在哪（文件和函数）、该用例 FAIL 的输出 |
| clean | 同一用例 OK 的输出 |
| 回退 | 一个不匹配的用例，走原版并 OK |
| 日志 | 原始日志路径 |

## 准备

需要一台装了 docker 的 x86 Linux 和一部 SM8750 手机。tvm-tirx 这边生成内核的目标文件，不需要 Hexagon SDK；SDK 只用来编 llama.cpp。

- **手机**：SM8750（骁龙 8 至尊版），打开开发者模式，adb 能连上。
- **llama.cpp**：从 aa16847（我们读源码用的版本）或更新的 master 开始。按 `docs/backend/snapdragon/README.md` 构建并推到手机：`./scripts/snapdragon/build.py --target adb --push`。它用 docker 镜像 `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`，镜像里带 Hexagon SDK 6.7.0.0（`HEXAGON_SDK_ROOT=/opt/hexagon/6.7.0.0`）。
- **tvm-tirx**：main 从源码构建。PyPI 上的 wheel 没有 Hexagon 代码生成。

```bash
git clone https://github.com/vinci-hit/tvm-tirx && cd tvm-tirx
git submodule update --init --recursive
CMAKE_ARGS="-DTVM_TIRX_USE_CUDA=OFF" uv sync --no-default-groups   # 约 10 分钟，自带能生成 Hexagon 代码的 LLVM 23
```

- **tvm-tirx 本机构建的坑**（复盘里遇到的）：GCC 9 解析不了依赖类型的成员模板调用（仓库已在 `ir_utils.cc` 加 `template` 修掉）；预编译 LLVM 静态库引用旧 libstdc++ 没有的 `std::__throw_bad_array_new_length`，要么换新一点的 GCC，要么自己补这个符号；预编译 Z3 有同样问题，可以先关掉 Z3（那样 harness 的符号检查用不了）。别装默认的开发依赖组（带 torch/CUDA，很占磁盘），用 `--no-default-groups`。
- **要拷进 llama.cpp 的文件**（第 1 步用）：tvm-tirx 的 `src/backend/hexagon/runtime/` 下的 `.c` 和 `.h`，以及 `3rdparty/tvm-ffi/include/tvm/ffi/c_api.h` 和 `3rdparty/tvm-ffi/3rdparty/dlpack/include/dlpack/dlpack.h`。

## 第 0 步：确认芯片参数，跑一遍原版作基线

先不改任何代码，用原版 llama.cpp 在手机上跑一次 HTP 的算子测试，确认环境能用，同时拿到芯片参数和一份基线：

```bash
./scripts/snapdragon/run.py --target adb --devices HTP0:0 -- test-backend-ops -b HTP0:0 -o ADD
```

日志里找这一行（`ggml-hexagon.cpp` 打印）：

```
ggml-hex: HTP0 hwinfo: threads N, hvx N, hmx N, vtcm N MB
```

| 参数 | 代码里的假设 | 在哪里改 |
| --- | --- | --- |
| hvx | 6 | 内核的 `workers=`（默认 6）和 `target_tags.py` 里 sm8750 的 `hvx` |
| hmx | 1 | 不用改；为 0 时跳过 HMX 内核（matmul、flash attention） |
| vtcm | 8 MB | `target_tags.py` 里 sm8750 的 `vtcm`，或建 Target 时传 `vtcm-capacity` |

内核实际能用的 VTCM 是 llama.cpp 会话拿到的 `ctx->vtcm_size`，不一定是整块 8 MB。内核需要的比这个多时，shim 会报错退出，不会写出界。

## 第 1 步：把内核编进 libggml-htp

内核在 tvm-tirx 这边编成 Hexagon 目标文件（`.o`），再和 runtime shim 一起链进 llama.cpp 的 `libggml-htp-v79.so`。每个内核的形状和类型在编译时就定死了，先按第 3 步挑好要测的形状。

1. **生成目标文件**（tvm-tirx 机器上，不需要 SDK）。用 `linker.export_objects`：要测的内核放进同一个 IRModule 一次编译，每个起不同的名字，目标文件留在一个目录里：

```python
from tvm_tirx.backend.hexagon.kernels import elementwise
from tvm_tirx.backend.hexagon.linker import export_objects

objs = export_objects(
    {"tirx_add_60x10": elementwise.make_binary("add", 60, 10)},
    "tirx_objs",
)
print(objs)  # 全部都要链
```

编译时链接回调可能被调不止一次。早先文档里的写法每次都从 `tirx_0.o` 编号，后一次会覆盖前一次的对象，内核符号就丢了；`export_objects` 跨回调连续编号，返回所有写出的文件。

得到的几个 `.o`（32 位 Hexagon ELF）全部都要链。每个内核导出一个函数 `__tvm_ffi_<名字>`，比如 `__tvm_ffi_tirx_add_60x10`，调用约定是 tvm-ffi 的 `TVMFFISafeCallType`：`int f(void* self, const TVMFFIAny* args, int32_t num_args, TVMFFIAny* result)`，返回 0 表示成功。参数顺序和形状看 `kernel.func.script()` 的函数签名。

2. **把 shim 和目标文件加进 libggml-htp**：在 `ggml/src/ggml-hexagon/htp/CMakeLists.txt` 的 `add_library(${HTP_LIB} SHARED ...)` 里加上 `tirx_hexagon_dma.c`、`tirx_hexagon_vtcm.c`、`tirx_hexagon_parallel.c`、`tirx_hexagon_hmx.c`、`tirx_hexagon_llamacpp.c` 和上一步的 `.o`，再加上它们的头文件、`c_api.h`、`dlpack.h` 所在目录。定义 `TIRX_HEXAGON_HMX_ASM`：HMX 指令只能用 SDK 的 clang 汇编，不定义的话 HMX 内核一调用就 abort。

3. **在 htp 里补一段 glue 代码**。llama.cpp 里没有 tvm-ffi 运行时，内核报错要用的函数自己给。`__TVMBackendSetDevice` 现在由 `tirx_hexagon_llamacpp_bind` 填（2026-12-11 起）；用旧版仓库的话，按下面注释里的写法自己填：

```c
#include <stdint.h>
#include "HAP_farf.h"
#include "htp-ctx.h"

void tirx_hexagon_llamacpp_bind(struct htp_context* ctx);  // tirx_hexagon_llamacpp.c

/* 内核参数检查失败时调用它报错。 */
void TVMFFIErrorSetRaisedFromCStrParts(const char* kind, const char** parts, int32_t n) {
  FARF(ERROR, "tirx: %s", kind);
  for (int32_t i = 0; i < n; ++i) FARF(ERROR, "tirx:   %s", parts[i] ? parts[i] : "");
}

/* 调第一个 TIRx 内核之前一定要 bind（复盘里漏调过，DSP 报 0x600A、
   主机报 dspqueue_read failed 0x2e）。bind 也填 __TVMBackendSetDevice：
   每个内核计算前都通过这个指针调一次，空着就是跳空指针。 */
void tirx_bind(struct htp_context* ctx) { tirx_hexagon_llamacpp_bind(ctx); }
```

`tirx_hexagon_llamacpp.c` 在用户机器上和 llama.cpp d264076 一起编过、跑过。它用到的 `htp_context` 字段是 `hvx_queue`、`n_hvx`、`dma[]`、`vtcm_base`、`vtcm_size`、`hmx_queue`。worker 池大小用的是 `n_hvx`（HVX 上下文数，SM8750 上 6），不是 `n_threads`（全部硬件线程，8）：`hvx_queue` 只有 `n_hvx` 个槽，按 8 发会失败。仓库里有对应的主机回归 `tests/python/backend/hexagon/runtime/test_llamacpp_bind.py`（假的 htp 头文件，8 线程、6 个 HVX）。

shim 出错时默认把消息写到 stderr 再 `abort()`，DSP 上看不到 stderr。编 shim 时用 `-include tirx_fail_hook.h` 带上下面两行，出错时 FARF 日志里才有原因：

```c
#include "HAP_farf.h"
#define TIRX_HEXAGON_FAIL_HOOK(what) FARF(ERROR, "tirx: %s", what)
```

## 第 2 步：结果对不上时，用 hexagon-sim 查指令语义

这一步只在第 3 步有算子数值不对、而 harness 里同样的输入算得对的时候做。harness 里 511/541 条 HVX 指令的语义来自 LLVM 的指令定义和 HVX 参考手册，车道顺序和舍入都没在 hexagon-sim 或真机上核对过，对不上最可能出在这里。

1. 把出错的内核缩小到几条指令：`kernel.func.script()` 里每个 `T.hvx.` 调用就是一条指令。
2. 用 SDK 的 `hexagon-clang`（`-mv79 -mhvx -mhvx-length=128B`）写一个只跑这几条指令的小程序，输入用出错的那组数据，在 SDK 自带的 `hexagon-sim` 上跑（参数以 SDK 文档为准）。
3. 和 harness 的结果逐条比：harness 的指令语义在 `python/tvm_tirx/backend/hexagon/harness/` 的 `hvx_sem.py`（按指令表生成）和 `hvx_sem_hand.py`（153 条手写）。哪条不一样，就把指令名和输入记下来带回来。

## 第 3 步：在设备上逐个跑算子

做法是在 htp 的算子分发里加一个分支：形状和类型正好是编译好的那个内核时调 TIRx 内核，其它情况照旧走原版；然后用 `test-backend-ops` 和 CPU 后端的结果比。它按 NMSE 判对错，阈值是每个算子自己的。

0. **先挑真实用例，再写固定形状的分支。** 复盘里第 8 组就是先按方便的 5×10 写分支，结果测试里根本没有这个形状，测试 OK 全是原版算的。要确认的是到了 DSP 上的真实 `ne[]`、`nb[]`、batch 语义、参数和类型：比如一元算子 `[10,5,1,1]` 到 DSP 一元路径会被拍平成 `[50,1,1,1]`，SUM_ROWS 的输出是 `[1,5]` 不是 `[5,1]`，SWIGLU 单输入 halves 模式输入宽 10、输出宽 5。拿不准时，把 `ne`/`nb` 临时写进输出，让测试的错误分支打印出来。
   **匹配门的两个坑**（2026-12-15 上机发现）：
   - **连续性**：用 `htp/htp-tensor.h` 的 `htp_tensor_is_contiguous(t, elem_size)`，它跳过 `ne[i]==1` 的维度。不要自己写 `nb[2] == nb[1]*ne[1]`：llama.cpp 认为长度为 1 的维度的步长没有意义（`htp_tensor_collapse_rows` 会把 `nb[3]` 设成 `nb[2]`，`dma-copy.h` 里有注释），view 也会带进别的值。另外 `GGML_HEXAGON_PROFILE=1` 在 `ne[2]=ne[3]=1` 时只打印 `nb[0]:nb[1]`，`SWIGLU|17408:512 ... |4:69632` 里的 69632 是 `nb[1]`，不是 `nb[2]`。
   - **GLU 两输入（split）**：判据是 `octx->src[1] != NULL`，和原版 `glu-ops.c` 一样；`op_params[1]` 是 `swapped`，只在单输入时有意义。GLU 种类直接看 HTP 操作码（`HTP_OP_GLU_SWIGLU` 等）；若要看 `op_params[0]`，它是 ggml 枚举 `REGLU=0, GEGLU=1, SWIGLU=2, ...`，不是 0。门写错时毒值放多少都不 FAIL，看起来像分发没调到。
1. **挑形状**：先不加 `-p` 跑一遍 `test-backend-ops -b HTP0:0 -o ADD`，输出里每个用例都带参数（`type=...,ne=[...]`）。挑连续存储、没有广播的用例，比如 ADD 的 `ne=[10,5,4,3]`：`ne[0]` 是一行的长度，其余几维相乘是行数，对应 `make_binary("add", 60, 10)`。
2. **接进分发**：`htp/main.c` 里 `case HTP_OP_ADD:` 那一组最后调 `op_binary(octx)`。在它前面加判断，形状和类型对上时调下面的 `tirx_call3`，返回非 0 就打日志并退回原版。`octx->ctx` 就是 `tirx_bind` 要的 `htp_context`（bind 一次就够），源张量在 `octx->src[]` 里，字段名见 `htp-ctx.h` 的 `struct htp_ops_context` 和 `struct htp_tensor`。

```c
#include "tvm/ffi/c_api.h"  /* TVMFFIAny、kTVMFFIDLTensorPtr；DLTensor 来自 dlpack.h */

typedef int (*tirx_fn)(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
int __tvm_ffi_tirx_add_60x10(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);

/* 三个 rows x cols 的 f32 张量 A、B、C（C = A + B），顺序同内核签名。 */
static int tirx_call3(tirx_fn f, void* a, void* b, void* c, int64_t rows, int64_t cols) {
  int64_t shape[2] = {rows, cols};
  void* data[3] = {a, b, c};
  DLTensor t[3];
  TVMFFIAny args[3];
  for (int i = 0; i < 3; ++i) {
    t[i] = (DLTensor){.data = data[i], .device = {kDLHexagon, 0}, .ndim = 2,
                      .dtype = {kDLFloat, 32, 1}, .shape = shape, .strides = NULL,
                      .byte_offset = 0};
    args[i] = (TVMFFIAny){.type_index = kTVMFFIDLTensorPtr, .v_ptr = &t[i]};
  }
  TVMFFIAny ret = {0};
  return f(NULL, args, 3, &ret);
}
```

3. **跑和看**：

```bash
./scripts/snapdragon/run.py --target adb --devices HTP0:0 -- test-backend-ops -b HTP0:0 -o ADD -p "10,5,4,3"
```

按“验收口径”做毒值和 clean 两轮，再加一个不匹配的回退用例。FARF 读不到，不靠日志判断有没有走分支。

要比快慢，等正确性验收完再做：限定 `-b HTP0`（不然日志里混着 GPUOpenCL 的行），统一形状和类型，先停掉手机上的业务负载并注意温度，解析时 MFLOPS/GFLOPS/TFLOPS 都要认，和去掉分支的原版各跑一次。

4. **顺序**：从只搬数据的算子测到 HMX。前一行没过就先别往下测，问题多半在大家共用的部分（DMA、VTCM、线程）。

结果列来自 2026-12-10 复盘（用户在 SM8750 上测，没有在这里重跑）。“双证”是上面验收口径里的毒值 FAIL + clean OK，只对列出的那个小形状和参数成立，不代表其它形状、类型和融合变体。

| # | ggml 算子（`-o`） | 内核（`kernels.` 下） | 主要验证 | 结果（2026-12-10） |
| --- | --- | --- | --- | --- |
| 1 | CPY | `cpy.make_kernel` | DMA、VTCM、f32 和 f16 互转 | 部分：f32/f16 四种组合 clean OK，但毒值放在 `op_cpy` 入口，只证明 handler 可达；要把毒值挪到 `tirx_try_cpy` 匹配之后重做 |
| 2 | ADD、SUB、MUL、DIV | `elementwise.make_binary` | 6 个 HVX 线程、DMA 流水线 | ADD、SUB 双证（连续 f32 5×10）；MUL、DIV 只有 clean，缺各自的毒值。已知漏洞：TIRx 两输入分支在 `n_srcs` 检查之前，`n_srcs > 2` 的融合用例会被误拦截，未修 |
| 3 | 一元算子（SILU、GELU、EXP 等） | `elementwise.make_unary` | exp、倒数等数学函数的精度 | ABS、NEG、SQR、SQRT 双证（50 个连续元素）；其余未测 |
| 4 | GLU 类（SWIGLU、GEGLU 等） | `glu.make_kernel` | 两个输入逐元素组合 | SWIGLU 双证（单输入 halves、非 view、非 swapped，5×5；2026-12-15 两输入 split 在真实形状 `{17408,512}`、`{17408,2048}` 双证）；SIGGLU 已编译但 `!src1` 门让它走不到，未验；其余未测 |
| 5 | RMS_NORM、NORM、L2_NORM | `norm.make_kernel` | 行内归约 | RMS_NORM 双证（eps=1e-6、无权重）；NORM、L2_NORM 和带权重/融合的未测 |
| 6 | SOFT_MAX | `softmax.make_kernel` | 行内最大值、exp、求和 | 双证（无 mask/sinks、scale=1、max_bias=0） |
| 7 | SUM_ROWS、SUM、ARGMAX、CUMSUM | `reduce.make_kernel`、`reduce.make_flat`、`cumsum.make_kernel` | 掩码存储、按元素顺序的循环、线程间合并 | 四个都双证（5×10 或 50 个元素的小形状） |
| 8 | GET_ROWS、SET_ROWS、CONCAT、PAD、REPEAT、ROLL、FILL、TRI | 同名模块的 `make_kernel` | 纯数据搬运、非对齐访问 | 撤回，0 个验收：选的固定形状测试里没有，OK 全是原版算的。正在返工，见下面“第 8 组” |
| 9 | ROPE | `rope.make_kernel` | sin/cos、奇偶交错 | 未测 |
| 10 | MUL_MAT（f32） | `matmul.make_kernel` | HVX 乘加 | 未测 |
| 11 | MUL_MAT（f16、Q4_0、Q8_0） | `matmul.make_hmx_kernel` | HMX 队列；权重 tile 布局要和 llama.cpp 重排后的一致 | 2026-12-11：Q4_0 prefill（4096 x 14336，512 token）起不来，内核要 49,960,960 字节 VTCM。权重 tile 布局和 `-mhmx` 构建已核对无误。内核之后改成激活按块分块（见下面“矩阵乘的分块”）。2026-12-14：f16 在 512 x 4096 x 14336 上 OK；Q4_0 / Q8_0 出 NaN，原因是内核按 640 / 1152 字节一行读 DDR 里的权重，而 llama.cpp 重排后是 576 / 1088 字节紧挨着放（见下面“量化权重在 DDR 里的布局”），已修，待重测 |
| 12 | FLASH_ATTN_EXT | `flash_attn.make_kernel` | HMX 和线程组配合 | 未测。2026-12-14 起 query 按块分块（见下面“flash attention 的 query 分块”），4096 个 query 的 perf 用例才放得下；2026-12-15 起一次调用算全部 head（见“flash attention 的多 head”） |

双证合计 13 个算子：ADD、SUB、ABS、NEG、SQR、SQRT、SWIGLU、RMS_NORM、SOFT_MAX、SUM_ROWS、SUM、ARGMAX、CUMSUM。

**worker 数**：曾经用 6 个 worker 生成（16 个内核、2 个 `.o`），对 15 类算子跑过 clean 小形状回归；但没有在 6 个 worker 下逐个重做毒值，5 行的小形状也不能保证 6 个 worker 都分到行。之后的产物（包括第 8 组）是 `workers=1` 生成的。记录里要写明用的是哪个。

**原版基线**（同一台手机，原版 HTP）：19,488 OK、379 FAIL、10,741 不支持。FAIL 集中在 MUL_MAT_ID（139）、MUL_MAT（118）、MUL_MAT_FUSION（57）、MUL_MAT_ADD（30），其余是 SSM_SCAN、GDN_PROLOGUE 等。基线里本来就 FAIL 的用例不能用来豁免 TIRx 分支。

**性能**：还没有可用的 TIRx 对原版同条件结论。旧的性能报告撤回（日志混了 GPU 后端，解析漏了 TFLOPS）。

### 第 8 组：先对齐 ggml 的真实语义

这三个算子不是改一下元素总数就能对上，仓库里加了按 ggml `ne`（最内轴在前）建内核的入口，并在 harness 里按 ggml 语义的 4 维参考验证过（`tests/python/backend/hexagon/lite/test_ggml_shapes.py`），没上过机：

| 算子 | 测试用例 | 错的拍平 | 对的做法 |
| --- | --- | --- | --- |
| CONCAT | dim=1，A `ne=[11,12,13,14]`，B `ne=[11,7,13,14]` | A=(11,2184)、B=(11,1274)：总数对，拼的块不对 | `concat.ggml_view(ne_a, ne_b, dim)` 给出 A=(182,132)、B=(182,77)、axis=1：每行是 dim 以上的一个 batch |
| SET_ROWS | 目标 `ne=[1,8,1,3]`，每批写 2 行 | 拍成 24 行后直接用 `make_kernel(24,6,1)`：索引是批内局部的，三批都会写到前两行 | `set_rows.make_kernel(8, 2, 1, batches=(1, 3))`：第 b 批第 j 行写到 `8*b + Idx`，即 0、1、8、9、16、17，没写到的行保留原值；索引 batch 可广播（`idx_batches=(ne11, ne12)`） |
| ROLL | `ne=[10,5,4,3]`，shift `(3,-2,1,-1)` | 60×10 矩阵上的二维 roll | `roll.make_ggml_kernel(ne, shift)`：只移一个轴时就是一次二维 roll（`ne=[42,512,1,1]`、shift `(4,0,0,0)` 对应 `make_kernel(512, 42, (0, 4))`，见 `roll.ggml_single_axis`）；多个轴时每个 `(i2, i3)` 批次是源批次 `(i2-s2, i3-s3)` 的二维 roll，构建时展开 |

SET_ROWS 的索引目前只支持 int32；ggml 的测试也有 I64 索引，那种要先在分支里判类型，不匹配就退回原版。GET_ROWS、PAD、REPEAT、FILL、TRI 要按同样的思路先查真实用例的 `ne` 和参数，再写分支。

## FLASH_ATTN_EXT prefill 对比

形状、编译核对、接线门和要带回的数，见 [FA_PREFILL_DEVICE_TEST.md](FA_PREFILL_DEVICE_TEST.md)。

## 预期的差异和已知风险

| 风险 | 会看到什么 | 怎么办 |
| --- | --- | --- |
| bind 没填 `__TVMBackendSetDevice` | 第一次调 TIRx 内核就崩 | 2026-12-11 起 bind 填它 |
| 匹配门自己判连续性 | 合法的连续张量被拒，测试 OK 但全是原版算的 | 用 `htp_tensor_is_contiguous`，见第 3 步第 0 条 |
| GLU split 判据写错 | 毒值不 FAIL | 判 `src[1] != NULL`，见第 3 步第 0 条 |
| 调内核前没 bind | DSP 报 `0x600A`，主机报 `dspqueue_read failed 0x2e` | 第一个 TIRx 内核之前调 `tirx_bind` |
| worker 池按 `n_threads` 绑 | 默认 launch 发 8 个任务，`hvx_queue` 只有 6 个槽 | 2026-12-11 起用 `n_hvx`；有主机回归 |
| 对象被覆盖 | 链接时找不到某些 `__tvm_ffi_*` | 用 `export_objects`，链它返回的全部 `.o` |
| DSP skel 没重建 | 改了代码，设备上表现不变 | 按构建部署清单单独重链 skel，host 库和 skel 成套部署 |
| 测试 OK 但没走 TIRx | 形状、参数不匹配，退回了原版 | 按验收口径做毒值 + clean |
| 固定参数的内核误拦截 | eps、mask、scale、swapped 等不同的用例算错 | 匹配门把参数也比上，并加回退用例 |
| 二元分支在 `n_srcs` 检查前 | `n_srcs > 2` 的融合用例丢输入 | 分支先查 `n_srcs == 2`（llama.cpp 那边，未修） |
| `tirx_hexagon_llamacpp.c` 换 llama.cpp 版本 | 编译报错（字段名、函数签名） | 照当前 llama.cpp 的 `htp-ctx.h`、`work-queue.h`、`hmx-queue.h` 改 |
| shim 出错时 abort，消息写在 stderr | DSP 会话直接崩，日志里没有原因 | 用第 1 步的 `TIRX_HEXAGON_FAIL_HOOK` 把消息转到 FARF |
| harness 把 qf32 当 IEEE float 算 | 结果最后几位和 harness 不同 | 正常；llama.cpp 自己的 HTP 算子也用 qf32，`test-backend-ops` 的阈值容得下 |
| HVX 指令语义没在真机核对过 | 某个算子 FAIL，harness 里却是对的 | 按第 2 步查 |
| 没定义 `TIRX_HEXAGON_HMX_ASM` | HMX 内核一调用就 abort | 编 shim 时加上这个宏 |
| 内核形状在编译时定死 | 形状不同时内核检查参数后返回非 0 | 分支里先比形状，不对就走原版 |
| VTCM 不够内核用 | 建内核时就报 `VTCMOverflowError`，列出最大的三个缓冲区；设备上是 shim 报错并 abort | 先看 `test_perf_shapes.py` 里这个形状是不是 fits；不是就不要上机 |
| 分块和线程分工照 llama.cpp 主机侧参数写的，没调过 | 可能比原版慢 | 这次只记数字，不调 |

## 测完需要带回来的结果

把这些贴回线程，下一步按结果定：修 bug、调参数，或者继续写算子。

已经带回来的（2026-12-10 复盘）：`hwinfo` 是 `threads 8, hvx 6, hmx 1, vtcm 8 MB`，和代码的假设一致；原版基线和第 3 步结果见上表。下一轮按“逐算子记录格式”每个算子带一行。

- [x] `hwinfo` 那一行的原文。
- [x] 原版 `test-backend-ops` 在 HTP0:0 上的结果（哪些算子 OK、FAIL、不支持），作为基线。
- [ ] 第 3 步表格里每一行的结果；FAIL 的贴出 `test-backend-ops` 打印的用例参数和 NMSE。
- [ ] 崩溃或挂住时的 FARF 日志（`tirx:` 开头的行）和当时在跑的内核。
- [ ] 编译、链接报错的原文，尤其是 `tirx_hexagon_llamacpp.c` 和 HMX shim 的。
- [ ] 可选：`perf` 模式下 TIRx 和原版的耗时。

## 矩阵乘的分块（2026-12-11）

第 2 组上机时，Q4_0 prefill 的真实 perf 用例（4096 个输出、k=14336、512 token）建不出内核：当时的内核把全部激活常驻 VTCM，f32 行 28 MiB 加 fp16 tile 14 MiB。原版同一个用例只用 7,270,400 字节，因为它在主机上解出 m、n 两个方向的块大小（`htp_mm_hmx_solve_2d_params_core`）。

现在两个内核都按同样的思路分块，只在云端的 harness 上验证过，没上设备：

- 激活按行分块，VTCM 里同一时刻只有一块；每一块下面把全部权重流一遍。块大小由 `matmul.layout` / `matmul.hmx_layout` 按预算解出来（`hxl.vtcm_budget()`，8 MiB 减 llama.cpp 的 128 字节 guard），优先让块数最少，因为每多一块权重就要多过一遍 DDR。
- 512 token、k=14336 的布局：HMX 是 4 块、每块 4 个行 tile（128 行）、每个 HMX job 1 个列 tile，f16 / Q4_0 / Q8_0 分别约 6.4 / 6.4 / 7.0 MiB；f32 是 4 块、每块 128 行、每个任务 1 行权重，约 7.8 MiB。token 再多只是块数变多，VTCM 不变。
- HMX 内核不再常驻 f32 行：一块的激活按列切片经两个小槽（各约 128 KiB）进来，线程组边搬边转成 fp16 tile。
- decode（1 到 8 token）的布局没变（1 块，每个 job 2 个列 tile），Q8_0 的 decode 之前也超预算（9.1 MiB），现在 7.6 MiB。

接进 llama.cpp 时内核的参数表没变（`Wt`、`X`、`Y`），形状仍然在生成时定死。重测时除了正确性，要记下原版同用例的 `vtcm` 和 `usec`，块数是我们这边和原版最可能不同的地方。

## 量化权重在 DDR 里的布局（2026-12-14）

Q4_0 / Q8_0 的 HMX 矩阵乘在设备上出 NaN（f16 同形状正常）。原因不在 dequant 指令：我们的指令序列和 llama.cpp 的 `dequantize_q4_0_fp16_tile_step` / `dequantize_q8_0_fp16_tile_step` 一模一样。原因是权重的 tile 间距：

- llama.cpp 重排后的张量里（`repack_to_tiled_grid_32`，`htp_tensor_get_tile_size`），tile 在 DDR 里紧挨着放，Q4_0 每个 576 字节、Q8_0 每个 1088 字节，整个张量正好是 `ggml_nbytes`。
- 只有搬进 VTCM 时才补到 640 / 1152（`htp_tensor_get_tile_padded_size`），这样 scale 能用对齐的 `vmem` 读；补齐是 DMA 做的：源行 576 字节，目的行间距 640。
- 之前我们的 `quant.tiles` 和内核都把 DDR 也当成 640 / 1152 一行，所以拿 llama.cpp 的缓冲区当 `Wt` 时，第一个 tile 之后全部错位，scale 读到了别的 tile 的量化字节（会是 inf / NaN）。harness 里喂 llama.cpp 的布局能复现（64 x 64 x 64：q4_0 4096 个输出里 399 个非有限值，q8_0 1370 个）。

现在 `Wt` 是 `(n/32 * k/32, 576)`（Q8_0 是 1088）的 uint8，直接传 llama.cpp 的 `src0->data` 就行；DMA 描述符是 `dst 间距 640, src 间距 576, 宽 576`。FFI 那边 `Wt` 的 DLTensor 形状要跟着改成 576 / 1088。

## flash attention 的 query 分块（2026-12-14）

之前的内核把一个头的全部 query 行常驻 VTCM（f32 Q 行、fp16 Q tile、f32 累加器、mask 槽、S/P/PV tile 都按 query 行数分配），4096 个 query 的 8 个 perf 用例要 9.6 到 34.8 MiB。现在按原版 `hmx_fa_find_chunk_size` 的 Br 思路分块，只在云端 harness 上验证过，没上设备：

- query 行按 32 行的 tile 分块，VTCM 里同一时刻只有一块；每一块下面把全部 K、V（和 mask 的对应行）流一遍。块大小由 `flash_attn.layout` 按预算解出来，块数最少优先，再把行平均分到各块。
- 4096 个 query、mask、kv 4096 或 65536：hs=64 和 128 是 2 块（每块 64 个行 tile），约 4.4 / 5.7 MiB；hs=256 是 3 块（每块 43 个行 tile），约 5.8 MiB；hs=512 是 4 块（每块 32 个行 tile），约 7.3 MiB。query 再多只是块数变多。
- 不再单独常驻 f32 Q 行：一块的 Q 先 DMA 进 f32 累加器，转成 fp16 tile 后累加器清零再用。
- 每块之间 KV 流水线排空一次（DMA 和 HMX 都收尾），块内的三级流水和以前一样。
- KV 块宽 `bc` 仍然固定 64；原版会按代价模型把 Bc 放大到 kv/3。这是重测时我们和原版最可能不同的地方，记下原版同用例的 `vtcm`、`Br`、`Bc`。

接进 llama.cpp 时参数表没变（`Q`、`K`、`V`、`Mask`、`Out`），形状生成时定死。

## flash attention 的多 head（2026-12-15）

之前内核只算一个 head：`Q` 是 `nq x d`，`K`/`V` 是 `nkv x d`，接进 llama.cpp 只能每个 head 调一次，GQA 时同一个 KV head 的 K/V 要搬 G 遍。现在一次调用算全部 head，按原版 HMX 路径的做法分组：

- `make_kernel(..., heads=, kv_heads=, mask_heads=, qkv=)`。query head `h` 用 KV head `h // G`，`G = heads // kv_heads`。
- 同一个 KV head 的 G 个 query head 叠进同一个 query 块（第 `g * npos + i` 行是 head `qh0 + g` 的第 `row0 + i` 个位置），K/V 每块只搬一次、只转一次 tile；decode（1 个 query）占一个 tile 的 G 行而不是 1 行。原版是 token 在外、head 在内地交错（`r = tq * G + g`），我们是 head 在外，这样 Q 和 Out 每个 head 一次 DMA。
- mask 只有一份（ggml `mask->ne[2] == 1`）时所有 head 共用，mask 槽只放这一块的 `npos` 行；mask 每个 head 一份时退化成一次一个 head（K/V 会多搬）。
- 布局（DLTensor 形状）：`qkv="head_major"`（test-backend-ops 默认，连续张量）：`Q` 是 `(heads*nq, d)`，`K`/`V` 是 `(kv_heads*nkv, 行宽)`；`qkv="token_major"`（模型图里 Q 是 permute 出来的视图、K/V 是 KV cache 的视图）：`Q` 是 `(nq, heads*d)`，`K`/`V` 是 `(nkv, kv_heads*行宽)`。`Out` 总是 ggml dst 的 `(nq, heads*dv)`，`Mask` 是 `(mask_heads*nq, nkv)`。
- test-backend-ops 里 `nh` 是 KV head 数、`nr23[0]` 是 GQA 比例，所以 `heads = nh * nr23[0]`、`kv_heads = nh`。`ne[3]`（batch）还不支持，需要的话按 batch 调多次。
- 只在云端 harness 上验证过，没上设备。

## 真实形状清单做完（2026-12-14）

`test_perf_shapes.py` 现在是 444 个用例全部 fits，没有 xfail（超预算），也没有 skip（表达不了）。最大的是 f32 矩阵乘 512 token（7.84 MiB），其次是 Q8_0 decode（7.62 MiB）。和上面两节一样，只在云端 harness 上验证过，没上设备。这一轮补的内核入口：

| perf 用例 | 内核 | 要注意的 |
| --- | --- | --- |
| SOFT_MAX 列数 >= 65536 | `softmax.make_kernel`（自动按列分块） | 两遍：先 max / sum，再归一化；一行由整个线程组分 |
| MUL_MAT k 不是 32 的倍数，FLASH_ATTN_EXT kv 不是 64 的倍数、head size 40 / 72 / 80 | `matmul.make_hmx_kernel`、`flash_attn.make_kernel` | 补零，或最后一块短 |
| FLASH_ATTN_EXT MLA（hsk != hsv）、q8_0 / q4_0 / bf16 / f8 KV | `flash_attn.make_kernel(dv=, kv_type=)` | KV 按 ggml 的行布局（`quant.block_rows`） |
| bf16 GLU / RMS_NORM / CPY，f8 GET_ROWS，q8_0 CONCAT，f32 <-> q4_0 CPY | 各自的 `make_kernel` | q4_0 量化和 ggml 参考实现逐位一致 |
| ROPE 部分旋转、M-RoPE、imrope、vision、freq factors、backward | `rope.make_kernel(mode=, n_dims=, ...)` | 参考是独立移植的 ggml-cpu 循环 |
| batched / broadcast MUL_MAT（KQ、KQV，n=1） | `matmul.make_batched` | HVX 路径，A 按 ggml 的步长读（permute 过的 K、2*n_kv 行的 V） |
| L2_NORM strided、CONCAT 非连续（GDN）、CPY permute [0,2,1,3]、batched transpose | `norm.make_kernel(x_view=)`、`concat.make_ggml_kernel`、`cpy.make_permuted`、`cpy.make_transposed(batch=)` | 视图按父张量传进来 |
| MEAN | `reduce.make_kernel(kind="mean")` | 原版 HTP 不支持 MEAN，会落回 CPU；拿它比性能比的是 CPU |
| RMS_NORM_MUL_ROPE | `rope.make_kernel(norm_eps=, norm_weight=, out_dtype=, dst_rows=)`；`rope=0` 的那个就是 `norm.make_kernel` | 我们一个内核做完 norm、乘权重、rope、set_rows；原版是 RMS_NORM_MUL、ROPE、SET_ROWS 三个 op。`Idx` 是 int32，`test-backend-ops` 给的行号是 int64，接的时候要先转 |

上机顺序还是先正确性后性能，每个算子按上面的验收规则单独留记录。

## 2026-12-11 仓库里改了什么

都只在云端的主机上验证过，没上设备：

- `tirx_hexagon_llamacpp.c`：worker 池用 `ctx->n_hvx`；bind 填 `__TVMBackendSetDevice`。主机回归 `test_llamacpp_bind.py`：用改之前的代码会失败，改之后通过。
- `linker.export_objects`：生成 `.o` 时跨回调连续编号，不覆盖。
- `ir_utils.cc`：GCC 9 的 `template` 消歧。
- `concat.ggml_view`、`set_rows.make_kernel(batches=..., idx_batches=...)`、`roll.make_ggml_kernel` / `roll.ggml_single_axis`：按 ggml 的 batch 语义建内核，`test_ggml_shapes.py` 按 ggml 语义的参考验证。

还没做、要在 llama.cpp 那边改的（不在这个仓库）：二元分支的 `n_srcs` 检查、SIGGLU 的 `!src1` 门、CPY 毒值位置、MUL/DIV 各自的毒值、第 8 组的 `tirx_try_*` 补齐和重新上机。LLVM 静态库缺 libstdc++ 符号的兼容补丁也没进仓库（它只在旧 GCC 上需要）。
