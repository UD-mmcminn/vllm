# Dedicated unquantized Flash Next build. This file is included before any
# CUTLASS or external-project configuration in CMakeLists.txt.
set(VLLM_SM70_EXT_SRC
  csrc/flash_next_sm70_bindings.cpp
  csrc/cuda_view.cu
  csrc/cuda_utils_kernels.cu
  csrc/activation_kernels.cu
  csrc/ngram_embedding_kernels.cu
  csrc/vocab_parallel_embedding_kernels.cu
  csrc/pos_encoding_kernels.cu
  csrc/layernorm_kernels.cu
  csrc/attention/merge_attn_states.cu
  csrc/sampler.cu
  csrc/topk.cu
  csrc/cache_kernels.cu)

set(VLLM_SM70_MOE_EXT_SRC
  csrc/moe/flash_next_sm70_bindings.cpp
  csrc/moe/flash_next_sm70_moe.cu
  csrc/moe/moe_align_sum_kernels.cu
  csrc/moe/topk_softmax_kernels.cu)

set_gencode_flags_for_srcs(
  SRCS ${VLLM_SM70_EXT_SRC} ${VLLM_SM70_MOE_EXT_SRC}
  CUDA_ARCHS "7.0")

define_extension_target(
  _C_stable_libtorch
  DESTINATION vllm
  LANGUAGE CUDA
  SOURCES ${VLLM_SM70_EXT_SRC}
  COMPILE_FLAGS ${VLLM_GPU_FLAGS}
  USE_SABI 3
  WITH_SOABI)

define_extension_target(
  _moe_C_stable_libtorch
  DESTINATION vllm
  LANGUAGE CUDA
  SOURCES ${VLLM_SM70_MOE_EXT_SRC}
  COMPILE_FLAGS ${VLLM_GPU_FLAGS}
  USE_SABI 3
  WITH_SOABI)

foreach(_TARGET _C_stable_libtorch _moe_C_stable_libtorch)
  target_compile_definitions(${_TARGET} PRIVATE
    USE_CUDA VLLM_FLASH_NEXT_SM70=1
    TORCH_TARGET_VERSION=0x020B000000000000ULL)
endforeach()

message(STATUS "Building FP16 Flash Next SM70 extensions; optional GPU projects disabled")
