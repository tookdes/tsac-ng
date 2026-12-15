cmake_minimum_required(VERSION 3.20)

# Keep the installed header, shared-library version and CLI in sync.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS include/tsac.h)
file(STRINGS include/tsac.h version_line REGEX "^#define TSAC_NG_VERSION ")
string(REGEX MATCH "[0-9]+[.][0-9]+[.][0-9]+" tsac_version "${version_line}")
project(tsac-ng VERSION "${tsac_version}" LANGUAGES C)

include(GNUInstallDirs)
include(CTest)
find_package(Threads REQUIRED)

option(TSAC_X86_AVX2 "Require AVX2 and FMA on every target CPU" OFF)
option(USE_VULKAN "Build the dynamically loaded Vulkan backend when headers exist" OFF)
set(TSAC_TEST_MODEL_DIR "" CACHE PATH "Optional directory containing the matching codec weights")
option(TSAC_TEST_VULKAN_TRANSFORMER "Run the model-backed experimental Vulkan Transformer interop tests" OFF)
option(TSAC_TEST_VULKAN_TRANSFORMER_LONG "Also test the 1024/1025-frame entropy stream boundary" OFF)

# Do not advertise incomplete research backends or silently run them on CPU.
foreach(backend CUDA HIP LLVM)
    if(USE_${backend})
        message(FATAL_ERROR
            "USE_${backend}=ON is unsupported: the experimental sources are not "
            "a working codec backend. Use the CPU build or -DUSE_VULKAN=ON.")
    endif()
endforeach()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(MSVC)
    add_compile_options(/W3 /utf-8 /fp:strict)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    # Probability rounding affects the bitstream. Keep explicit fmaf calls,
    # but do not let the compiler contract or reassociate other operations.
    add_compile_options(-Wall -Wextra -Wno-unused-parameter -fno-fast-math -ffp-contract=off)
endif()
set(tsac_x86_pattern "^(x86_64|AMD64|amd64|x64|i[3-6]86)$")
if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "${tsac_x86_pattern}")
    # Some cross toolchains accept __builtin_cpu_supports but lack its
    # runtime symbols. Probe at link time, never by running a target binary.
    include(CheckCSourceCompiles)
    check_c_source_compiles([=[
        int main(void) {
            return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        }
    ]=] TSAC_HAS_CPU_SUPPORTS)
    if(NOT TSAC_HAS_CPU_SUPPORTS)
        add_compile_definitions(TSAC_SCALAR_ONLY)
    endif()
endif()
if(TSAC_X86_AVX2)
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "${tsac_x86_pattern}")
        message(FATAL_ERROR "TSAC_X86_AVX2 requires an x86 target")
    endif()
    if(MSVC)
        add_compile_options(/arch:AVX2)
    else()
        add_compile_options(-mavx2 -mfma)
    endif()
endif()

set(TSAC_HAVE_VULKAN OFF)
if(USE_VULKAN)
    find_path(Vulkan_INCLUDE_DIRS vulkan/vulkan.h
        HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VULKAN_SDK}/include"
              "$ENV{ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/windows-x86_64/sysroot/usr/include")
    if(EXISTS "${Vulkan_INCLUDE_DIRS}/vulkan/vulkan.h")
        set(TSAC_HAVE_VULKAN ON)
        if(WIN32 AND EXISTS "${Vulkan_INCLUDE_DIRS}/android")
            # Do not put the NDK's libc headers on the Windows include path.
            file(COPY "${Vulkan_INCLUDE_DIRS}/vulkan" DESTINATION "${CMAKE_BINARY_DIR}/vk_inc")
            if(EXISTS "${Vulkan_INCLUDE_DIRS}/vk_video")
                file(COPY "${Vulkan_INCLUDE_DIRS}/vk_video" DESTINATION "${CMAKE_BINARY_DIR}/vk_inc")
            endif()
            set(Vulkan_INCLUDE_DIRS "${CMAKE_BINARY_DIR}/vk_inc")
        endif()
    else()
        message(WARNING "vulkan/vulkan.h not found; building CPU-only. Install Vulkan headers or set Vulkan_INCLUDE_DIRS.")
    endif()
endif()
message(STATUS "tsac-ng ${PROJECT_VERSION}: Vulkan=${TSAC_HAVE_VULKAN}, require AVX2+FMA=${TSAC_X86_AVX2}")
if(TSAC_TEST_VULKAN_TRANSFORMER_LONG AND NOT TSAC_TEST_VULKAN_TRANSFORMER)
    message(FATAL_ERROR "Long Vulkan Transformer tests require TSAC_TEST_VULKAN_TRANSFORMER=ON")
endif()
if(TSAC_TEST_VULKAN_TRANSFORMER)
    if(NOT BUILD_TESTING OR NOT TSAC_HAVE_VULKAN OR NOT IS_DIRECTORY "${TSAC_TEST_MODEL_DIR}")
        message(FATAL_ERROR
            "Vulkan Transformer tests require BUILD_TESTING=ON, a Vulkan build and TSAC_TEST_MODEL_DIR")
    endif()
    foreach(model dac_mono_q8 tsac_mono_q8 dac_stereo_q8 tsac_stereo_q8)
        if(NOT EXISTS "${TSAC_TEST_MODEL_DIR}/${model}.bin")
            message(FATAL_ERROR "Vulkan Transformer tests require ${model}.bin in TSAC_TEST_MODEL_DIR")
        endif()
    endforeach()
endif()

add_library(tsac-ng-lib SHARED
    src/tsac_codec.c
    src/tsac_transformer.c
    src/tsac_normal_decode.c
    src/dac_model.c
    src/txc_format.c
    src/model_loader.c
    src/cpu_decoder.c
    src/range_coder.c
    src/cuda_stubs.c
    src/hip_stubs.c
    src/llvm_stubs.c
)
target_include_directories(tsac-ng-lib
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE src src/vulkan)
target_link_libraries(tsac-ng-lib PRIVATE Threads::Threads)
if(NOT WIN32)
    target_link_libraries(tsac-ng-lib PRIVATE m)
endif()
if(TSAC_HAVE_VULKAN)
    target_sources(tsac-ng-lib PRIVATE src/vulkan/vulkan_arch.c)
    target_include_directories(tsac-ng-lib PRIVATE "${Vulkan_INCLUDE_DIRS}")
    target_compile_definitions(tsac-ng-lib PRIVATE USE_VULKAN)
    target_link_libraries(tsac-ng-lib PRIVATE ${CMAKE_DL_LIBS})
else()
    target_sources(tsac-ng-lib PRIVATE src/vulkan_stubs.c)
endif()
set_target_properties(tsac-ng-lib PROPERTIES
    VERSION "${PROJECT_VERSION}"
    SOVERSION "${PROJECT_VERSION_MAJOR}"
    OUTPUT_NAME tsac-ng
    PDB_NAME tsac-ng-lib
    WINDOWS_EXPORT_ALL_SYMBOLS ON)

add_executable(tsac-ng src/main.c)
target_link_libraries(tsac-ng PRIVATE tsac-ng-lib)
if(TSAC_HAVE_VULKAN)
    target_compile_definitions(tsac-ng PRIVATE USE_VULKAN)
endif()

# Permit running the installed CLI directly from a relocatable staging tree.
if(UNIX)
    file(RELATIVE_PATH lib_from_bin "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBDIR}")
    if(APPLE)
        set_target_properties(tsac-ng PROPERTIES INSTALL_RPATH "@loader_path/${lib_from_bin}")
    else()
        set_target_properties(tsac-ng PROPERTIES INSTALL_RPATH "$ORIGIN/${lib_from_bin}")
    endif()
endif()
install(TARGETS tsac-ng tsac-ng-lib
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES include/tsac.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES LICENSE THIRD_PARTY.md DESTINATION "${CMAKE_INSTALL_DOCDIR}")

if(BUILD_TESTING)
    add_test(NAME cli_help COMMAND tsac-ng --help)
    set_tests_properties(cli_help PROPERTIES PASS_REGULAR_EXPRESSION "tsac-ng version ${PROJECT_VERSION}")

    foreach(test test_codec test_cpu_dispatch test_wav)
        add_executable(${test} tests/${test}.c)
        target_include_directories(${test} PRIVATE include src)
        if(NOT WIN32)
            target_link_libraries(${test} PRIVATE m)
        endif()
        add_test(NAME ${test} COMMAND ${test})
    endforeach()
    target_link_libraries(test_codec PRIVATE tsac-ng-lib)
    target_link_libraries(test_cpu_dispatch PRIVATE Threads::Threads)
    # The planner only uses device-limit numbers, not Vulkan headers, an ICD or weights.
    add_executable(test_vk_plan tests/test_vk_plan.c)
    target_include_directories(test_vk_plan PRIVATE src)
    add_test(NAME test_vk_plan COMMAND test_vk_plan)

    # Never fetch weights during configure, build or test.
    add_executable(test_transformer src/test_transformer.c)
    target_include_directories(test_transformer PRIVATE src)
    target_link_libraries(test_transformer PRIVATE tsac-ng-lib)
    if(TSAC_TEST_MODEL_DIR)
        add_test(NAME transformer_mono COMMAND test_transformer
            "${TSAC_TEST_MODEL_DIR}/dac_mono_q8.bin" "${TSAC_TEST_MODEL_DIR}/tsac_mono_q8.bin")
    endif()

    if(TSAC_HAVE_VULKAN)
        add_executable(test_vk_transformer tests/test_vk_transformer.c)
        target_include_directories(test_vk_transformer PRIVATE include src)
        target_link_libraries(test_vk_transformer PRIVATE tsac-ng-lib)
        if(TSAC_TEST_VULKAN_TRANSFORMER)
            function(tsac_add_vk_interop name model frames books streams labels timeout)
                add_test(NAME "${name}" COMMAND test_vk_transformer
                    "${TSAC_TEST_MODEL_DIR}/dac_${model}_q8.bin" "${TSAC_TEST_MODEL_DIR}/tsac_${model}_q8.bin"
                    "${frames}" "${books}" "${streams}")
                set_tests_properties("${name}" PROPERTIES LABELS "${labels}" TIMEOUT "${timeout}")
            endfunction()
            foreach(model mono stereo)
                tsac_add_vk_interop("vk_transformer_${model}" "${model}" 16 6 1 "vulkan-transformer" 300)
                if(TSAC_TEST_VULKAN_TRANSFORMER_LONG)
                    # q1 keeps boundary and CPU refills tractable; use the CLI matrix for q6/max-quality.
                    tsac_add_vk_interop("vk_transformer_${model}_1024" "${model}" 1024 1 1
                        "vulkan-transformer;vulkan-transformer-long" 3600)
                    tsac_add_vk_interop("vk_transformer_${model}_1025" "${model}" 1025 1 2
                        "vulkan-transformer;vulkan-transformer-long" 3600)
                endif()
            endforeach()
        endif()
    endif()

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME test_validate_local COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_validate_local.py")
        if(UNIX)
            add_test(NAME test_download_models COMMAND "${Python3_EXECUTABLE}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_download_models.py")
        endif()
    endif()
endif()
