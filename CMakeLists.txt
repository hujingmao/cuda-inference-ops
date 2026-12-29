cmake_minimum_required(VERSION 3.24)
project(cuda_inference_ops LANGUAGES CXX CUDA)

add_library(cuda_inference_ops SHARED
    src/residual_add.cu
    src/rmsnorm.cu
)

set_target_properties(cuda_inference_ops PROPERTIES
    CXX_STANDARD 17
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)
