cmake_minimum_required(VERSION 3.20)
project(MobileVecDevice LANGUAGES C CXX ASM)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(SDK "${HEXAGON_SDK_ROOT}")
if(NOT EXISTS "${SDK}/build/cmake/hexagon_fun.cmake")
    message(FATAL_ERROR "Configure this project with the Hexagon SDK toolchain")
endif()
include("${SDK}/build/cmake/hexagon_fun.cmake")
include_directories(
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/inc"
    "${SDK}/incs"
    "${SDK}/incs/stddef"
    "${SDK}/utils/examples"
)
set(NO_QURT_INC 1)

if(OS_TYPE STREQUAL "HLOS" OR ANDROID)
    set(MOBILEVEC_SEARCH_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/mobilevec_paper_search.cpp"
        CACHE FILEPATH "MobileVec search source for Android")
    add_library(calculator SHARED "${CMAKE_CURRENT_BINARY_DIR}/calculator_stub.c")
    build_idl(inc/calculator.idl calculator)
    choose_dsprpc("${DSP_TYPE}" rpc)
    link_custom_library(calculator ${rpc})
    function(mobilevec_app target)
        add_executable(${target} src/calculator_main.c "${SDK}/utils/examples/dsp_capabilities_utils.c" ${ARGN})
        add_dependencies(${target} calculator)
        target_compile_options(${target} PRIVATE -O3 -fopenmp)
        target_link_libraries(${target} calculator omp log m)
        link_custom_library(${target} rpcmem)
        link_custom_library(${target} ${rpc})
    endfunction()
    mobilevec_app(calculator_device src/calculator_test.c src/index_update.c "${MOBILEVEC_SEARCH_SOURCE}")
    set_target_properties(calculator_device PROPERTIES OUTPUT_NAME calculator)
    add_executable(index_update_test src/index_update.c src/index_update_test.c)
    target_link_libraries(index_update_test m)
    copy_binaries(calculator_device calculator)
else()
    set(MOBILEVEC_SDK_EXAMPLE "${SDK}/examples/calculator/src" CACHE PATH "Local SDK RPC lifecycle and version sources")
    include_directories("${SDK}/libs/worker_pool/inc" "${SDK}/libs/qhl_hvx/inc/qhblas_hvx")
    add_library(calculator_skel SHARED
        "${CMAKE_CURRENT_BINARY_DIR}/calculator_skel.c"
        "${MOBILEVEC_SDK_EXAMPLE}/calculator_imp.c"
        "${MOBILEVEC_SDK_EXAMPLE}/version.c"
        src/calculator_imp.c
    )
    build_idl(inc/calculator.idl calculator_skel)
    foreach(dep qhl_hvx compute_res worker_pool_static)
        link_custom_library(calculator_skel ${dep})
    endforeach()
    copy_binaries(calculator_skel)
endif()
