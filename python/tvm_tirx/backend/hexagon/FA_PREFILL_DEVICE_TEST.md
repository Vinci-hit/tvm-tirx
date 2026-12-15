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

## 1. 形状（`make_test_cases_perf()`；f16 K/V、单个广播 mask、无 sinks/ALiBi/softcap、`kv_view=1`）

| 名 | hsk=hsv | nh（KV head） | nr23 | Q head | kv | nb | `-p` 正则 | op_flops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | 128 | 8 | [4,1] | 32 | 4096 | 4096 | `hsk=128,hsv=128,nh=8,nr23=\[4,1\],kv=4096,nb=4096,` | 274.88 GFLOP |
| P2 | 256 | 4 | [6,1] | 24 | 4096 | 512 | `hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=4096,nb=512,` | 51.54 GFLOP |
| P3 | 256 | 4 | [6,1] | 24 | 16384 | 512 | `hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=16384,nb=512,` | 206.16 GFLOP |
| P4 | 64 | 8 | [8,1] | 64 | 4096 | 4096 | `hsk=64,hsv=64,nh=8,nr23=\[8,1\],kv=4096,nb=4096,` | 274.88 GFLOP |

`flash_attn.PREFILL_CASES` 里就是这张表。

## 2. 编内核，并且编完立刻核对

```python
import re
import tvm_tirx.backend.hexagon.linker as linker
from tvm_tirx.backend.hexagon.kernels import flash_attn

kernels = {}
for name, (hs, nh, g, kv, nb) in flash_attn.PREFILL_CASES.items():
    k = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, workers=6)
    s = k.func.script()
    print(name, re.search(r"def flash_attn\(.*", s).group(0))
    print(name, "K stride", set(re.findall(r"address_of\(K\[\w+ \* (\d+)", s)), "期望", 2 * kv)
    kernels[f"tirx_fa_{name.lower()}"] = k
print(linker.export_objects(kernels, "out/fa_prefill"))
```

必须看到：
- 签名里 `K: T.Tensor((nh*2*kv, hs), T.float16)`。例如 P2 是 `(32768, 256)`。
- `K stride {'<2*kv>'}`。P1、P2 是 8192，P3 是 32768，P4 是 8192。

不对就停下，别上机，先查 tvm-tirx 的版本（要求 main 包含本 PR）和本地改动。
`.o` 进 skel 前要整棵重编：`rm -rf CMakeFiles/ggml-htp-v79.dir libggml-htp-v79.so && ninja`。只重编一个 obj 会因为 LTO 起不了 session（0x80000402）。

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
2. 毒值：在 TIRx 分支里、内核返回之后把 `dst` 第一个元素写成 NaN，应该 FAIL。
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
