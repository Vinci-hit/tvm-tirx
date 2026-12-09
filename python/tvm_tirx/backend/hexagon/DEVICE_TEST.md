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

2026-12-08，对应 main 的 c83b829。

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

1. **生成目标文件**（tvm-tirx 机器上，不需要 SDK）。把原来的链接函数换成一个只保留 `.o` 的函数；要测的内核放进同一个 IRModule 一次编译，每个起不同的名字：

```python
import shutil
from pathlib import Path

import tvm_ffi
import tvm_tirx
import tvm_tirx.backend.hexagon.linker  # 先让原来的链接函数注册，下面才能覆盖它
from tvm_tirx.backend.hexagon.kernels import elementwise

OUT = Path("tirx_objs")
OUT.mkdir(exist_ok=True)

def keep_objects(so_name, objs, extra_args=None):
    for i, obj in enumerate(objs):
        shutil.copy(getattr(obj, "value", obj), OUT / f"tirx_{i}.o")
    Path(so_name).write_bytes(b"")
    return 0

tvm_ffi.register_global_func("tvm.contrib.hexagon.link_shared", keep_objects, override=True)

kernels = {
    "tirx_add_60x10": elementwise.make_binary("add", 60, 10),
}
funcs = {
    name: k.func.with_attr("global_symbol", name).with_attr("tirx.noalias", True)
    for name, k in kernels.items()
}
target = tvm_tirx.target.Target("qcom/sm8750")
tvm_tirx.compile(tvm_tirx.IRModule(funcs), target=tvm_tirx.target.Target(target, target))
```

得到的几个 `.o`（32 位 Hexagon ELF）全部都要链。每个内核导出一个函数 `__tvm_ffi_<名字>`，比如 `__tvm_ffi_tirx_add_60x10`，调用约定是 tvm-ffi 的 `TVMFFISafeCallType`：`int f(void* self, const TVMFFIAny* args, int32_t num_args, TVMFFIAny* result)`，返回 0 表示成功。参数顺序和形状看 `kernel.func.script()` 的函数签名。

2. **把 shim 和目标文件加进 libggml-htp**：在 `ggml/src/ggml-hexagon/htp/CMakeLists.txt` 的 `add_library(${HTP_LIB} SHARED ...)` 里加上 `tirx_hexagon_dma.c`、`tirx_hexagon_vtcm.c`、`tirx_hexagon_parallel.c`、`tirx_hexagon_hmx.c`、`tirx_hexagon_llamacpp.c` 和上一步的 `.o`，再加上它们的头文件、`c_api.h`、`dlpack.h` 所在目录。定义 `TIRX_HEXAGON_HMX_ASM`：HMX 指令只能用 SDK 的 clang 汇编，不定义的话 HMX 内核一调用就 abort。

3. **在 htp 里补一段 glue 代码**。llama.cpp 里没有 tvm-ffi 运行时，内核要用的两个函数自己给：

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

/* 每个内核计算前都会通过这个指针调一次“设置设备”，bind 没有填它，
   不补的话第一次调用就会跳到空指针。 */
extern void* __TVMBackendSetDevice __attribute__((weak));
static int tirx_set_device(int device_type, int device_id) {
  (void)device_type;
  (void)device_id;
  return 0;
}

void tirx_bind(struct htp_context* ctx) {
  tirx_hexagon_llamacpp_bind(ctx);
  if (&__TVMBackendSetDevice != NULL) __TVMBackendSetDevice = (void*)tirx_set_device;
}
```

`tirx_hexagon_llamacpp.c` 从没编译过（它要 SDK 和 llama.cpp 的 htp 头文件）。它用到的 `htp_context` 字段（`hvx_queue`、`n_threads`、`dma[]`、`vtcm_base`、`vtcm_size`、`hmx_queue`）在 aa16847 的 `htp-ctx.h` 里都有；换了更新的 llama.cpp，可能要按新的头文件改。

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

在分支里加一行 FARF，先确认日志里确实走到了 TIRx 分支，再看 OK / FAIL。要比快慢，把模式换成 `perf`（`test-backend-ops perf ...`），和去掉分支的原版各跑一次。

4. **顺序**：从只搬数据的算子测到 HMX。前一行没过就先别往下测，问题多半在大家共用的部分（DMA、VTCM、线程）。

| # | ggml 算子（`-o`） | 内核（`kernels.` 下） | 主要验证 | 结果 |
| --- | --- | --- | --- | --- |
| 1 | CPY | `cpy.make_kernel` | DMA、VTCM、f32 和 f16 互转 | 未测 |
| 2 | ADD、SUB、MUL、DIV | `elementwise.make_binary` | 6 个 HVX 线程、DMA 流水线 | 未测 |
| 3 | 一元算子（SILU、GELU、EXP 等） | `elementwise.make_unary` | exp、倒数等数学函数的精度 | 未测 |
| 4 | GLU 类（SWIGLU、GEGLU 等） | `glu.make_kernel` | 两个输入逐元素组合 | 未测 |
| 5 | RMS_NORM、NORM、L2_NORM | `norm.make_kernel` | 行内归约 | 未测 |
| 6 | SOFT_MAX | `softmax.make_kernel` | 行内最大值、exp、求和 | 未测 |
| 7 | SUM_ROWS、SUM、ARGMAX、CUMSUM | `reduce.make_kernel`、`reduce.make_flat`、`cumsum.make_kernel` | 掩码存储、按元素顺序的循环、线程间合并 | 未测 |
| 8 | GET_ROWS、SET_ROWS、CONCAT、PAD、REPEAT、ROLL、FILL、TRI | 同名模块的 `make_kernel` | 纯数据搬运、非对齐访问 | 未测 |
| 9 | ROPE | `rope.make_kernel` | sin/cos、奇偶交错 | 未测 |
| 10 | MUL_MAT（f32） | `matmul.make_kernel` | HVX 乘加 | 未测 |
| 11 | MUL_MAT（f16、Q4_0、Q8_0） | `matmul.make_hmx_kernel` | HMX 队列；权重 tile 布局要和 llama.cpp 重排后的一致 | 未测 |
| 12 | FLASH_ATTN_EXT | `flash_attn.make_kernel` | HMX 和线程组配合 | 未测 |

## 预期的差异和已知风险

| 风险 | 会看到什么 | 怎么办 |
| --- | --- | --- |
| bind 没填 `__TVMBackendSetDevice` | 第一次调 TIRx 内核就崩 | 第 1 步的 glue 代码已经补上，仓库里回头再修 |
| `tirx_hexagon_llamacpp.c` 从没编译过 | 编译报错（字段名、函数签名） | 照当前 llama.cpp 的 `htp-ctx.h`、`work-queue.h`、`hmx-queue.h` 改 |
| shim 出错时 abort，消息写在 stderr | DSP 会话直接崩，日志里没有原因 | 用第 1 步的 `TIRX_HEXAGON_FAIL_HOOK` 把消息转到 FARF |
| harness 把 qf32 当 IEEE float 算 | 结果最后几位和 harness 不同 | 正常；llama.cpp 自己的 HTP 算子也用 qf32，`test-backend-ops` 的阈值容得下 |
| HVX 指令语义没在真机核对过 | 某个算子 FAIL，harness 里却是对的 | 按第 2 步查 |
| 没定义 `TIRX_HEXAGON_HMX_ASM` | HMX 内核一调用就 abort | 编 shim 时加上这个宏 |
| 内核形状在编译时定死 | 形状不同时内核检查参数后返回非 0 | 分支里先比形状，不对就走原版 |
| VTCM 不够内核用 | shim 报错并 abort | 换小一点的形状或块大小 |
| 分块和线程分工照 llama.cpp 主机侧参数写的，没调过 | 可能比原版慢 | 这次只记数字，不调 |

## 测完需要带回来的结果

把这些贴回线程，下一步按结果定：修 bug、调参数，或者继续写算子。

- [ ] `hwinfo` 那一行的原文。
- [ ] 原版 `test-backend-ops` 在 HTP0:0 上的结果（哪些算子 OK、FAIL、不支持），作为基线。
- [ ] 第 3 步表格里每一行的结果；FAIL 的贴出 `test-backend-ops` 打印的用例参数和 NMSE。
- [ ] 崩溃或挂住时的 FARF 日志（`tirx:` 开头的行）和当时在跑的内核。
- [ ] 编译、链接报错的原文，尤其是 `tirx_hexagon_llamacpp.c` 和 HMX shim 的。
- [ ] 可选：`perf` 模式下 TIRx 和原版的耗时。
