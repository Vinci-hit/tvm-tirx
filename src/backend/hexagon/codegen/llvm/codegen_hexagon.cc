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

#ifdef TVM_LLVM_VERSION

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/IntrinsicsHexagon.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/MDBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/Alignment.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <tvm/codegen/codegen.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/function.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/support/file_utils.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../../../codegen/build_common.h"
#include "../../../../codegen/llvm/codegen_cpu.h"
#include "../../../../codegen/llvm/llvm_instance.h"
#include "../../../../runtime/metadata.h"
#include "../hexagon_fallback_module.h"

namespace tvm {
namespace codegen {

TVM_FFI_INLINE int GetVectorBytes(const PrimType& dtype) {
  TVM_FFI_ICHECK(dtype.IsFixedLengthVector() || dtype.IsScalar());
  return static_cast<int>(dtype.StorageBytes());
}

// Hexagon code generation
class CodeGenHexagon final : public CodeGenCPU {
 public:
  void Init(const std::string& module_name, LLVMTarget* llvm_target,
            ffi::Optional<ffi::String> system_lib_prefix, bool dynamic_lookup,
            bool target_c_runtime) override;
  void InitTarget() final;

  using CodeGenCPU::Dispatch_;
  llvm::Value* Dispatch_(const TensorLoadObj* op) override;
  void Dispatch_(const BindObj* op) override;
  void Dispatch_(const RegionStmtObj* op) override;
  void AddFunction(const GlobalVar& gvar, const Function& f) override;
  llvm::Value* CreateIntrinsic(const CallObj* op) override;

  llvm::Value* CreateCallExtern(Type ret_type, ffi::String global_symbol,
                                const ffi::Array<Expr>& args, bool skip_first_arg) override;
  llvm::Value* CreateCallExternQHL(Type ret_type, ffi::String global_symbol,
                                   const ffi::Array<PrimExpr>& args, bool skip_first_arg);

  llvm::Module* GetModulePtr() const { return module_.get(); }

  uint64_t GetTypeSizeInBits(llvm::Type* type) const {
#if TVM_LLVM_VERSION >= 160
    return data_layout_->getTypeSizeInBits(type).getFixedValue();
#else
    return data_layout_->getTypeSizeInBits(type).getFixedSize();
#endif
  }

 protected:
  void CreatePrintf(const std::string& format, llvm::ArrayRef<llvm::Value*> format_args) final;
  bool ShouldSkipOptionalPass(llvm::StringRef pass_id) const override;

 private:
  TypedPointer CreateBufferPtr(llvm::Value* buffer_ptr, Type buffer_element_type,
                               llvm::ArrayRef<llvm::Value*> indices, Type value_type) final;

  bool IsQHLFunction(const std::string& func);

  // -- VTCM arena ---------------------------------------------------------------
  // `global.vtcm` tensors are placed at static offsets in a VTCM region that the
  // host binds before the kernel runs (src/backend/hexagon/runtime/tirx_hexagon_vtcm.h),
  // like static __shared__ variables in a CUDA kernel. Tensors allocated in a
  // parallel region get one copy per worker, after the launching thread's tensors.
  void AllocVtcmTensor(const BindObj* op, const CallObj* buffer_call);
  llvm::Value* VtcmBase();
  // Base pointer of the arena in each LLVM function (the kernel, an outlined
  // compute scope, or a parallel lambda), and the calls whose sizes are patched
  // once the whole PrimFunc has been generated.
  std::unordered_map<llvm::Function*, llvm::Value*> vtcm_base_;
  std::unordered_map<llvm::Function*, int64_t> vtcm_worker_bytes_;
  std::vector<llvm::CallInst*> vtcm_acquire_calls_;
  std::vector<std::pair<llvm::CallInst*, llvm::Function*>> vtcm_worker_calls_;
  int64_t vtcm_main_bytes_{0};

  llvm::Value* VectorLookupLoad(TensorVar buffer, PrimType buffer_type,
                                ffi::Array<PrimExpr> indices);
  llvm::Value* Intrinsic(llvm::Intrinsic::ID, llvm::ArrayRef<llvm::Value*> args);
  std::vector<std::string> fqhl_list_ = {
      "tvm_vect_qhmath_hvx_cos_ahf",     "tvm_vect_qhmath_hvx_tanh_ahf",
      "tvm_vect_qhmath_hvx_sigmoid_ahf", "tvm_vect_qhmath_hvx_sin_ahf",
      "tvm_vect_qhmath_hvx_sqrt_ahf",    "tvm_vect_qhmath_hvx_exp_ahf",
      "tvm_vect_qhmath_hvx_tan_ahf",     "tvm_vect_qhmath_hvx_floor_ahf",
      "tvm_vect_qhmath_hvx_ceil_ahf",    "tvm_vect_qhmath_hvx_pow_ahf"};
};

void CodeGenHexagon::Init(const std::string& module_name, LLVMTarget* llvm_target,
                          ffi::Optional<ffi::String> system_lib_prefix, bool dynamic_lookup,
                          bool target_c_runtime) {
  CodeGenCPU::Init(module_name, llvm_target, system_lib_prefix, dynamic_lookup, target_c_runtime);
}

void CodeGenHexagon::InitTarget() {
  native_vector_bits_ = 64;                       // Assume "scalar" vectors at first.
  const auto hvx_length_feature = "+hvx-length";  // +hvx-length{64|128}b
  for (const std::string& f : llvm_target_->GetTargetFeatures()) {
    llvm::StringRef fs(f);
#if TVM_LLVM_VERSION >= 180
    if (!fs.starts_with(hvx_length_feature)) continue;

    TVM_FFI_ICHECK(fs.ends_with("b")) << "malformed target feature: " << f;
#else
    if (!fs.startswith(hvx_length_feature)) continue;

    TVM_FFI_ICHECK(fs.endswith("b")) << "malformed target feature: " << f;
#endif

    int hvx_bytes = 0;
    size_t len_begin = std::strlen(hvx_length_feature);
    TVM_FFI_ICHECK(!fs.substr(len_begin, fs.size() - len_begin - 1).getAsInteger(10, hvx_bytes))
        << "invalid HVX length in feature string: " << f;
    TVM_FFI_ICHECK(hvx_bytes == 64 || hvx_bytes == 128)
        << "invalid HVX vector length: " << hvx_bytes << ", should be 64 or 128";
    native_vector_bits_ = hvx_bytes * 8;
    // There should only be one hvx-length...
    break;
  }
  CodeGenCPU::InitTarget();
}

llvm::Value* CodeGenHexagon::CreateCallExternQHL(Type ret_type, ffi::String global_symbol,
                                                 const ffi::Array<PrimExpr>& args,
                                                 bool skip_first_arg) {
  PrimType arg_ty = args[1].ty();
  int num_lanes = arg_ty.lanes();
  int vector_length = native_vector_bits_ / arg_ty.bits();
  num_lanes = ((num_lanes + vector_length - 1) / vector_length) * vector_length;
  std::vector<llvm::Value*> vect_split;
  for (int i = 0; i < num_lanes / vector_length; ++i) {
    std::vector<llvm::Value*> sub_vect_val;
    std::vector<llvm::Type*> arg_types;
    for (size_t k = skip_first_arg; k < args.size(); ++k)
      sub_vect_val.push_back(
          CodeGenCPU::CreateVecSlice(MakeValue(args[k]), i * vector_length, vector_length));
    for (llvm::Value* v : sub_vect_val) {
      arg_types.push_back(v->getType());
    }
    llvm::FunctionType* ftype = llvm::FunctionType::get(arg_types[0], arg_types, false);
    llvm::Function* f = module_->getFunction(MakeStringRef(global_symbol));
    if (f == nullptr) {
      f = llvm::Function::Create(ftype, llvm::Function::ExternalLinkage,
                                 MakeStringRef(global_symbol), module_.get());
    }
    auto ext_callee = llvm::FunctionCallee(f);
    vect_split.push_back(builder_->CreateCall(ext_callee, sub_vect_val));
  }
  return CodeGenCPU::CreateVecConcat(vect_split);
}

bool CodeGenHexagon::IsQHLFunction(const std::string& func) {
  return std::find(fqhl_list_.begin(), fqhl_list_.end(), func) != fqhl_list_.end();
}

llvm::Value* CodeGenHexagon::CreateCallExtern(Type ret_type, ffi::String global_symbol,
                                              const ffi::Array<Expr>& args, bool skip_first_arg) {
  if (IsQHLFunction(global_symbol)) {
    PrimType arg_ty = args[1].as_or_throw<PrimExpr>().ty();
    int num_lanes = arg_ty.lanes();
    int vector_length = native_vector_bits_ / arg_ty.bits();
    if (num_lanes > vector_length) {
      return CreateCallExternQHL(ret_type, global_symbol, args.as_or_throw<ffi::Array<PrimExpr>>(),
                                 skip_first_arg);
    }
  }
  return CodeGenCPU::CreateCallExtern(ret_type, global_symbol, args, skip_first_arg);
}

void CodeGenHexagon::AddFunction(const GlobalVar& gvar, const Function& f) {
  vtcm_base_.clear();
  vtcm_worker_bytes_.clear();
  vtcm_acquire_calls_.clear();
  vtcm_worker_calls_.clear();
  vtcm_main_bytes_ = 0;
  CodeGenCPU::AddFunction(gvar, f);
  auto u32 = [&](int64_t v) {
    TVM_FFI_CHECK(v >= 0 && v <= INT64_C(0xFFFFFFFF), ValueError)
        << "VTCM arena of " << gvar->name_hint << " needs " << v << " bytes";
    return llvm::ConstantInt::get(t_int32_, static_cast<uint64_t>(v));
  };
  for (llvm::CallInst* call : vtcm_acquire_calls_) {
    call->setArgOperand(0, u32(vtcm_main_bytes_));
  }
  for (auto& [call, lambda] : vtcm_worker_calls_) {
    call->setArgOperand(0, u32(vtcm_main_bytes_));
    call->setArgOperand(1, u32(vtcm_worker_bytes_[lambda]));
  }
}

void CodeGenHexagon::Dispatch_(const BindObj* op) {
  static const auto scope_vtcm = runtime::MemoryScope::Get("global.vtcm");
  if (const auto* call = op->value.as<CallObj>();
      call && call->op.same_as(tirx::alloc_tensor_op()) &&
      call->ty_args[0].as_or_throw<tirx::TensorType>()->scope == scope_vtcm) {
    return AllocVtcmTensor(op, call);
  }
  CodeGenCPU::Dispatch_(op);
}

void CodeGenHexagon::Dispatch_(const RegionStmtObj* op) {
  if (op->op.same_as(tirx::compute_scope_op())) {
    // Do not outline a compute_scope that captures HVX vector values by value:
    // LLVM's Hexagon VLIW packetizer can bundle a caller-side vector argument
    // load (`vmemu`) into the same packet as `call *_compute_`, causing stale
    // V-register reads on device.
    for (const Var& v : tvm::UndefinedVars(op->body, {})) {
      auto prim_ty = v->ty.as<PrimType>();
      if (prim_ty && prim_ty.value().IsFixedLengthVector()) {
        EmitDebugLocation(op);
        this->Dispatch(op->body);
        return;
      }
    }
  }
  CodeGenCPU::Dispatch_(op);
}

bool CodeGenHexagon::ShouldSkipOptionalPass(llvm::StringRef pass_id) const {
  // ArgumentPromotionPass hoists unconditional HVX vector loads out of internal
  // noinline helpers (such as `*_compute_` from tirx.compute_scope) and passes
  // `<32 x i32>` HVX vectors by value via fastcc. On Hexagon (LLVM 23),
  // HexagonVLIWPacketizer can bundle a caller-side `v1 = vmemu(...)` load into
  // the same VLIW packet as `call *_compute_`, causing silent miscomputation on
  // device. Keep pointer parameters in place so vector loads stay in the callee.
  return pass_id.contains("ArgumentPromotionPass");
}

llvm::Value* CodeGenHexagon::VtcmBase() {
  auto it = vtcm_base_.find(function_);
  if (it != vtcm_base_.end()) return it->second;
  // Call the runtime once, at the entry of the current LLVM function.
  llvm::BasicBlock* current = builder_->GetInsertBlock();
  llvm::BasicBlock* entry = &(function_->getEntryBlock());
  builder_->SetInsertPoint(entry, entry->getFirstInsertionPt());
  llvm::CallInst* base = nullptr;
  if (parallel_env_.penv == nullptr) {
    // void* tirx_hexagon_vtcm_acquire(uint32_t nbytes)
    auto* ftype = llvm::FunctionType::get(t_void_p_, {t_int32_}, false);
    auto callee = module_->getOrInsertFunction("tirx_hexagon_vtcm_acquire", ftype);
    base = builder_->CreateCall(callee, {ConstInt32(0)});
    vtcm_acquire_calls_.push_back(base);
  } else {
    // void* tirx_hexagon_vtcm_worker(uint32_t offset, uint32_t per_worker, int32_t task_id,
    //                                const TVMParallelGroupEnv* penv)
    auto* ftype = llvm::FunctionType::get(
        t_void_p_, {t_int32_, t_int32_, t_int32_, parallel_env_.penv->getType()}, false);
    auto callee = module_->getOrInsertFunction("tirx_hexagon_vtcm_worker", ftype);
    llvm::Value* task_id = var_map_.at(parallel_env_.task_id.value().get());
    base =
        builder_->CreateCall(callee, {ConstInt32(0), ConstInt32(0), task_id, parallel_env_.penv});
    vtcm_worker_calls_.emplace_back(base, function_);
  }
  builder_->SetInsertPoint(current);
  vtcm_base_[function_] = base;
  return base;
}

void CodeGenHexagon::AllocVtcmTensor(const BindObj* op, const CallObj* buffer_call) {
  auto ty = buffer_call->ty_args[0].as_or_throw<tirx::TensorType>();
  tvm::Tuple shape = tvm::Tuple(ty->shape);
  DLDataType dtype = ty->dtype->dtype;
  TensorVar buffer = op->var.as_or_throw<TensorVar>();
  EmitDebugLocation(op);
  TVM_FFI_ICHECK_EQ(shape->fields.size(), 1)
      << "LLVM codegen only supports flat 1-d buffer allocation, but allocation of " << buffer->name
      << " is " << shape->fields << "-d";
  const IntImmObj* dim_imm = shape->fields[0].as<IntImmObj>();
  TVM_FFI_CHECK(dim_imm, ValueError)
      << "global.vtcm tensor " << buffer->name << " needs a constant size";
  int64_t count = static_cast<int64_t>(dim_imm->value);
  TVM_FFI_CHECK(count > 0, ValueError)
      << "global.vtcm tensor " << buffer->name << " needs a positive size";
  llvm::Type* elem = DTypeToLLVMType(PrimType(dtype));
  int64_t nbytes = static_cast<int64_t>(data_layout_->getTypeAllocSize(elem)) * count;
  // HVX vectors are 128 bytes; keep every tensor vector-aligned.
  int64_t align = std::max<int64_t>(128, buffer.ty()->data_alignment);
  bool worker = parallel_env_.penv != nullptr;
  int64_t& top = worker ? vtcm_worker_bytes_[function_] : vtcm_main_bytes_;
  int64_t offset = (top + align - 1) / align * align;
  top = offset + nbytes;

  llvm::Value* base = VtcmBase();
  llvm::Value* buf = builder_->CreateInBoundsGEP(t_int8_, base, ConstInt32(offset));
  StorageInfo& info = alloc_storage_info_[buffer.get()];
  info.alignment = static_cast<int>(align);
  buf = builder_->CreatePointerCast(
      buf, llvmGetPointerTo(elem, buf->getType()->getPointerAddressSpace()));
  AddDebugInformation(buf, buffer);
  TVM_FFI_ICHECK(!var_map_.count(buffer.get()));
  var_map_[buffer.get()] = buf;
  DictAttrs annotations = buffer_call->attrs.as_or_throw<DictAttrs>();
  if (annotations->dict.count(tvm::tirx::attr::kVolatile.name)) {
    volatile_buf_.insert(buffer.get());
  }
}

llvm::Value* CodeGenHexagon::Dispatch_(const TensorLoadObj* op) {
  // Check if we can generate a vector lookup.
  if (!op->indices[0].as<prim::RampObj>()) {
    if (auto* vlut = VectorLookupLoad(op->source.as_or_throw<tvm::tirx::TensorVar>(),
                                      op->ty.as_or_throw<PrimType>(), op->indices)) {
      return vlut;
    }
  }
  return CodeGenCPU::Dispatch_(op);
}

llvm::Value* CodeGenHexagon::CreateIntrinsic(const CallObj* op) {
  return CodeGenCPU::CreateIntrinsic(op);
}

void CodeGenHexagon::CreatePrintf(const std::string& format,
                                  llvm::ArrayRef<llvm::Value*> format_args) {
  // This function generates LLVM instructions to call HAP_debug_v2,
  // as if the FARF macro in `HAP_farf.h` were called as
  // FARF(ALWAYS, format, format_args[0], format_args[1], ...)
  std::string func_name = "HAP_debug_v2";

  llvm::Function* func = module_->getFunction(func_name);
  if (func == nullptr) {
    llvm::FunctionType* ftype = llvm::FunctionType::get(
        t_void_, {t_int32_, llvmGetPointerTo(t_char_, 0), t_int32_, llvmGetPointerTo(t_char_, 0)},
        true);
    func = llvm::Function::Create(ftype, llvm::Function::ExternalLinkage, func_name, module_.get());
  }

  // There is no such filename/line number for this print statement
#if TVM_LLVM_VERSION >= 200
  llvm::Value* filename = builder_->CreateGlobalString("generated-LLVM-code", "dummy_filename");
  llvm::Value* format_str = builder_->CreateGlobalString(format, "printf_format_str");
#else
  llvm::Value* filename = builder_->CreateGlobalStringPtr("generated-LLVM-code", "dummy_filename");
  llvm::Value* format_str = builder_->CreateGlobalStringPtr(format, "printf_format_str");
#endif

  // The value of FARF_ALWAYS_LEVEL, defined as HAP_LEVEL_HIGH
  llvm::Value* level = ConstInt32(2);

  llvm::Value* line_number = ConstInt32(1);

  std::vector<llvm::Value*> func_args = {level, filename, line_number, format_str};
  func_args.insert(func_args.end(), format_args.begin(), format_args.end());

  builder_->CreateCall(func, func_args);
}

CodeGenLLVM::TypedPointer CodeGenHexagon::CreateBufferPtr(llvm::Value* buffer_ptr,
                                                          Type buffer_element_type,
                                                          llvm::ArrayRef<llvm::Value*> indices,
                                                          Type value_type) {
  // Flat indices get delegated to the LLVM codegen.
  if (indices.size() == 1) {
    return CodeGenCPU::CreateBufferPtr(buffer_ptr, buffer_element_type, indices, value_type);
  }

  TVM_FFI_ICHECK_EQ(indices.size(), 2)
      << "CodegenHexagon supports 1-d and 2-d physical buffers, received " << indices.size()
      << "-d buffer indices";

  // Use the first index to identify the pointer.
  Type type_void_ptr = PtrType::VoidPtrType();
  CodeGenLLVM::TypedPointer buffer_chunk_ptr_ptr =
      CodeGenCPU::CreateBufferPtr(buffer_ptr, type_void_ptr, {indices[0]}, type_void_ptr);
  llvm::Value* buffer_chunk_ptr =
      builder_->CreateLoad(buffer_chunk_ptr_ptr.type, buffer_chunk_ptr_ptr.addr);

  // Then delegate the CodeGenLLVM to find the value from the second
  // index.
  return CodeGenCPU::CreateBufferPtr(buffer_chunk_ptr, buffer_element_type, {indices[1]},
                                     value_type);
}

llvm::Value* CodeGenHexagon::Intrinsic(llvm::Intrinsic::ID IntID,
                                       llvm::ArrayRef<llvm::Value*> args) {
#if TVM_LLVM_VERSION >= 200
  llvm::Function* intf =
      llvm::cast<llvm::Function>(llvm::Intrinsic::getOrInsertDeclaration(module_.get(), IntID, {}));
#else
  llvm::Function* intf = llvm::Intrinsic::getDeclaration(module_.get(), IntID);
#endif
  auto intf_callee = llvm::FunctionCallee(intf);
  std::vector<llvm::Value*> conv_args;
  llvm::FunctionType* intf_type = intf->getFunctionType();
  TVM_FFI_ICHECK(args.size() == intf_type->getNumParams());

  for (int i = 0, e = static_cast<int>(args.size()); i != e; ++i) {
    llvm::Value* arg = args[i];
    auto* need_type = llvm::dyn_cast<llvm::VectorType>(intf_type->getParamType(i));
    auto* have_type = llvm::dyn_cast<llvm::VectorType>(arg->getType());
    if (need_type != nullptr && have_type != nullptr && need_type != have_type) {
      int need_width = GetTypeSizeInBits(need_type);
      int have_width = GetTypeSizeInBits(have_type);
      if (need_width == have_width) {
        if (need_width == native_vector_bits_ || need_width == 2 * native_vector_bits_) {
          arg = builder_->CreateBitCast(arg, need_type);
        }
      }  // TODO(joshherr-quic): add handling of v128i1 <-> v1024i1
    }
    conv_args.push_back(arg);
  }
  return builder_->CreateCall(intf_callee, conv_args);
}

llvm::Value* CodeGenHexagon::VectorLookupLoad(TensorVar buffer, PrimType buffer_type,
                                              ffi::Array<PrimExpr> indices) {
  PrimExpr index = indices[0];
  PrimType index_ty = index.ty();
  if (!index_ty.IsFixedLengthVector()) {
    return nullptr;
  }

  if (buffer_type.bits() != 8) return nullptr;

  int table_elem_count =
      sym::Analyzer()->Simplify(buffer.shape()[0]).as<IntImmObj>()->value.as<int>().value();
  if (table_elem_count <= 0 || table_elem_count > 256) return nullptr;

  auto int32 = PrimType::Int(32);
  auto native_vector_bytes = native_vector_bits_ / 8;

  // Indexes
  llvm::Value* trunc = MakeValue(prim::Cast(index_ty.WithBits(8), index));
  llvm::Value* index_pad = CreateVecPad(trunc, native_vector_bytes);

  // Values
  std::vector<llvm::Value*> vloads;
  PrimType table_type = buffer_type.WithLanes(table_elem_count);

  auto table_all = MakeValue(
      TensorLoad(buffer, {
                             prim::Ramp(IntImm(int32, 0), IntImm(int32, 1), table_elem_count),
                         }));

  // The number of value vectors should be a power of 2.
  int table_vec_count = llvm::PowerOf2Ceil(GetVectorBytes(table_type) / native_vector_bytes);
  int table_vec_length = native_vector_bytes / GetVectorBytes(buffer_type);
  for (int i = 0; i != table_vec_count; ++i) {
    // CreateVecSlice will generate undefs for elements outside the source vector.
    vloads.push_back(CreateVecSlice(table_all, i * table_vec_length, table_vec_length));
  }

#define VLO(x) Intrinsic(llvm::Intrinsic::hexagon_V6_lo_128B, {x})
#define VHI(x) Intrinsic(llvm::Intrinsic::hexagon_V6_hi_128B, {x})
#define VXOR(x, y) Intrinsic(llvm::Intrinsic::hexagon_V6_vxor_128B, {x, y})
#define VSHUFF(x) Intrinsic(llvm::Intrinsic::hexagon_V6_vshuffb_128B, {x})
#define VSPLATB(x) Intrinsic(llvm::Intrinsic::hexagon_V6_lvsplatb_128B, {x})
#define VLUT32(x, y, z) Intrinsic(llvm::Intrinsic::hexagon_V6_vlutvvbi_128B, {x, y, z})
#define VLUT32_OR(v, x, y, z) \
  Intrinsic(llvm::Intrinsic::hexagon_V6_vlutvvb_oracci_128B, {v, x, y, z})

  // Shuffle table bytes:
  // 127, 63,  126, 62,........68, 4,  67, 3,  66, 2,  65, 1,  64, 0
  std::vector<llvm::Value*> table;
  for (int i = 0; i != table_vec_count; ++i) table.push_back(VSHUFF(vloads[i]));

  // Get each 32 byte sub-table's output
  std::vector<llvm::Value*> results;
  int table_iters = table_elem_count / 32;
  for (int i = 0; i < table_iters; ++i)
    results.push_back(VLUT32(index_pad, table[i / 4], ConstInt32(i % 8)));

  // Combine outputs
  llvm::Value* result = results[0];
  for (int i = 1; i < table_iters; ++i) result = VXOR(result, results[i]);

  llvm::Type* res_type = result->getType();
  llvm::Type* ret_type = DTypeToLLVMType(buffer_type);
  if (res_type == ret_type) {
    return result;
  }

  int res_bits = GetTypeSizeInBits(res_type);
  int ret_bits = GetTypeSizeInBits(ret_type);
  TVM_FFI_ICHECK_GE(res_bits, ret_bits);
  if (ret_bits < res_bits) {
    llvm::Type* res_byte_type = llvm::VectorType::get(t_int8_, res_bits / 8, /*Scalable*/ false);
    result = CreateVecSlice(builder_->CreateBitCast(result, res_byte_type), 0, ret_bits / 8);
  }
  if (result->getType() != ret_type) {
    return builder_->CreateBitCast(result, ret_type);
  }
  return result;

#undef VLUT32_OR
#undef VLUT32
#undef VSPLATB
#undef VSHUFF
#undef VXOR
#undef VHI
#undef VLO
}

namespace {
[[maybe_unused]] std::ostream& operator<<(std::ostream& os, const llvm::Module& m) {
  std::string ms;
  llvm::raw_string_ostream sos(ms);
  sos << m;
  os << sos.str();
  return os;
}

void ProcessLLVMOptions(const std::vector<std::string>& llvm_vec) {
  if (llvm_vec.empty()) return;

  // LLVM options.
  std::vector<const char*> starts;
  std::transform(llvm_vec.begin(), llvm_vec.end(), std::back_inserter(starts),
                 std::mem_fn(&std::string::c_str));
  const char** args = &starts.front();

  llvm::cl::ParseCommandLineOptions(static_cast<int>(llvm_vec.size()), args);
}
}  // namespace

ffi::Module BuildHexagon(IRModule mod, Target target) {
  LLVMInstance llvm_instance;
  auto split = [](const std::string& str, char delim = ' ') {
    std::vector<std::string> vec;
    std::string tmp;
    for (std::istringstream iss(str); std::getline(iss, tmp, delim);) {
      vec.push_back(tmp);
    }
    return vec;
  };
  std::string llvm_options_str = "llvm";
  if (const auto& llvm_options = target->GetAttr<ffi::Array<ffi::String>>("llvm-options")) {
    for (const ffi::String& s : llvm_options.value()) llvm_options_str += "," + s;
  }
  // Postprocess the LLVM options string: replace '@' with '=', and ',' with ' '.
  for (size_t i = 0, e = llvm_options_str.size(); i != e; ++i) {
    switch (llvm_options_str[i]) {
      case '@':
        llvm_options_str[i] = '=';
        break;
      case ',':
        llvm_options_str[i] = ' ';
        break;
    }
  }

  // The vector of LLVM options is treated at "argv" from "main(argc, argv)". The entry at
  // position 0 is the name of the executable, and is ignored by the LLVM cl::option parser.
  // Make sure it's set to "llvm" (tvm.target.hexagon does that).
  std::vector<std::string> llvm_options_vec = split(llvm_options_str);
  assert(llvm_options_vec.size() >= 1 && llvm_options_vec[0] == "llvm");
  llvm_options_vec.insert(std::next(llvm_options_vec.begin()),
                          {"-hexagon-small-data-threshold=0", "-hexagon-autohvx=1"});

  // Process extra command line options for LLVM. Make sure it's only
  // done once. This must come before LLVMTarget below saves and applies its scoped
  // options: parsed later, the first build's llvm-options would override them for that
  // build, and the values LLVMTarget restores on exit would predate the parse.
  static bool CallOnce = (ProcessLLVMOptions(llvm_options_vec), true);
  (void)CallOnce;

  // These options must not affect later compilation for other targets. LLVMTarget
  // restores the previous values when Hexagon compilation leaves this scope; inside it they
  // take precedence over the target's llvm-options.
  ffi::Array<ffi::String> scoped_options{"-force-target-max-vector-interleave:uint=1"};
#if TVM_LLVM_VERSION >= 230 && TVM_LLVM_VERSION < 240
  // LLVM 23's post-RA pass handle-qfp-spills-refills (HexagonPostRAHandleQFP.cpp, new in 23.1)
  // fixes up spills and refills of qf32/qf16 values on v79. It needs a register of zeroes, and
  // HexagonPostRAHandleQFP::findAllocatableReg returns V30 without checking liveness. V30 is
  // not reserved, so the register allocator may keep a live value there, which the pass then
  // overwrites with `V30 = V6_vd0`. -verify-machineinstrs rejects the result ("Using an
  // undefined physical register") in most flash attention builds, and the builds where a
  // nonzero value was overwritten computed wrong results on device. Without the pass, a
  // spilled qf value keeps only its IEEE-754 bits (v79 drops a register's extended qfloat
  // state on a store). This is llvm/llvm-project#237215, fixed on main by reserving V30
  // (#243763, November 2026) but in no 23.1.x release (23.1.8 checked). LLVM 24 will have
  // the fix, and main has moved the option into Hexagon's library options.
  scoped_options.push_back("-disable-handle-qfp:bool=true");
#endif
  auto target_config = target->ToConfig();
  target_config.Set("cl-opt", scoped_options);
  LLVMTargetInfo target_info(llvm_instance, target_config);
  With<LLVMTarget> llvm_target(llvm_instance, target_info);

  auto cg = std::make_unique<CodeGenHexagon>();

  std::string entry_func;

  for (auto kv : mod->functions) {
    if (!kv.second->IsInstance<FunctionObj>()) {
      // (@jroesch): we relax constraints here, relax functions will just be ignored.
      DLOG(INFO) << "Can only lower IR Module with Functions, but got " << kv.second->GetTypeKey();
      continue;
    }
    auto f = kv.second.as_or_throw<Function>();
    if (f->HasNonzeroAttr(tvm::tirx::attr::kIsEntryFunc.name)) {
      auto global_symbol = f->GetAttr(tvm::attr::kGlobalSymbol);
      TVM_FFI_ICHECK(global_symbol.has_value());
      entry_func = global_symbol.value();
    }
  }

  cg->Init("TVMHexagonModule", llvm_target.get(), std::nullopt, false, false);
  cg->AddFunctionsOrdered(mod->functions.begin(), mod->functions.end());
  if (entry_func.length() != 0) {
    cg->AddMainFunction(entry_func);
  }

  // Uncomment to get the LLVM module right out of codegen, before optimizations.
  // std::cerr << "HexagonModule.0 {\n" << *cg->GetModulePtr() << "}\n";
  std::unique_ptr<llvm::Module> module = cg->Finish();

  enum CodeGenFileType { Asm, Obj, IR, BC };

  auto EmitToString = [&llvm_target](const llvm::Module& m, CodeGenFileType cgft) {
    std::string out;

    if (cgft == IR || cgft == BC) {
      llvm::raw_string_ostream os(out);
      if (cgft == IR)
        m.print(os, nullptr);
      else
        llvm::WriteBitcodeToFile(m, os);
    } else if (cgft == Asm || cgft == Obj) {
#if TVM_LLVM_VERSION <= 170
      auto ft = cgft == Asm ? llvm::CGFT_AssemblyFile : llvm::CGFT_ObjectFile;
#else
      auto ft =
          cgft == Asm ? llvm::CodeGenFileType::AssemblyFile : llvm::CodeGenFileType::ObjectFile;
#endif

      llvm::SmallString<16384> ss;  // Will grow on demand.
      llvm::raw_svector_ostream os(ss);
      std::unique_ptr<llvm::Module> cm = llvm::CloneModule(m);
      llvm::legacy::PassManager pass;
      llvm::TargetMachine* tm = llvm_target->GetOrCreateTargetMachine();
      TVM_FFI_ICHECK(tm->addPassesToEmitFile(pass, os, nullptr, ft) == 0)
          << "Cannot emit target code";
      pass.run(*cm.get());
      out.assign(ss.c_str(), ss.size());
    }

    return out;
  };

  auto SaveToFile = [](const std::string& data, const std::string& suffix) {
    llvm::SmallString<64> file_name;
    int fd;
    std::error_code ec = llvm::sys::fs::createTemporaryFile("tvm", suffix, fd, file_name);
    TVM_FFI_ICHECK_EQ(static_cast<bool>(ec), false) << ec.message();
    llvm::raw_fd_ostream file(fd, true);
    file << data;
    TVM_FFI_ICHECK(!file.has_error()) << file.error().message();
    // If there is an error, execution will never get here, but return
    // {ec, name} anyway to allow caller to handle error conditions.
    // This way the "TVM_FFI_ICHECK" above can be removed with minimal effort.
    return std::make_pair(file.error(), std::string(file_name.c_str()));
  };

  std::string asm_str = EmitToString(*module.get(), Asm);
  std::string obj_str = EmitToString(*module.get(), Obj);
  std::string ir_str = EmitToString(*module.get(), IR);
  std::string bc_str = EmitToString(*module.get(), BC);

  std::string o_name = SaveToFile(obj_str, "o").second;
  std::string so_name(o_name, 0, o_name.size() - 1);
  so_name += "so";

  const auto f = tvm::ffi::Function::GetGlobal("tvm.contrib.hexagon.link_shared");
  TVM_FFI_ICHECK(f.has_value()) << "tvm.contrib.hexagon.link_shared does not to exist, "
                                   "load the Hexagon backend linker";

  ffi::Array<Expr> o_names = {StringImm(o_name)};
  ffi::Map<ffi::String, ffi::String> extra_args;
  if (target->attrs.count("mcpu")) {
    std::string mcpu = target->attrs.at("mcpu").as_or_throw<ffi::String>();
#if TVM_LLVM_VERSION >= 180
    TVM_FFI_ICHECK(llvm::StringRef(mcpu).starts_with("hexagon"))
#else
    TVM_FFI_ICHECK(llvm::StringRef(mcpu).startswith("hexagon"))
#endif
        << "unexpected -mcpu value in target:" << mcpu;
    extra_args.Set("hex_arch", llvm::StringRef(mcpu).drop_front(strlen("hexagon")).str());
  }
  int rc = (*f)(so_name, o_names, extra_args).cast<int>();
  TVM_FFI_ICHECK(rc == 0) << "Failed to link " << so_name;

  // The new design takes Bytes (not a filename); slurp the linked .so into
  // memory.  Receiver materializes the bytes back to a tempfile internally
  // before dlopen.
  std::string so_data = support::ReadBytesFromFile(so_name);

  // Pack auxiliaries into the unified source map.  Variant lets text blobs
  // (asm/ll) and binary blobs (obj/bc) coexist in their natural form.
  target::HexagonSourceMap source;
  source.Set("s", ffi::Variant<ffi::String, ffi::Bytes>(ffi::String(asm_str)));
  source.Set("ll", ffi::Variant<ffi::String, ffi::Bytes>(ffi::String(ir_str)));
  source.Set("obj", ffi::Variant<ffi::String, ffi::Bytes>(ffi::Bytes(obj_str)));
  source.Set("bc", ffi::Variant<ffi::String, ffi::Bytes>(ffi::Bytes(bc_str)));

  return target::HexagonModuleCreateWithFallback(ffi::Bytes(std::move(so_data)), "so",
                                                 ExtractFuncInfo(mod), std::move(source));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("target.build.hexagon", BuildHexagon)
      .def_packed("tvm.codegen.llvm.target_hexagon",
                  [](const ffi::PackedArgs& targs, ffi::Any* rv) {
                    *rv = static_cast<void*>(new CodeGenHexagon());
                  });
}

}  // namespace codegen
}  // namespace tvm

#endif  // TVM_LLVM_VERSION
