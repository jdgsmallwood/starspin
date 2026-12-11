set(NUMBER_BEAMS 1 CACHE STRING "Number of beams for configurable pipeline applications")

add_executable(adaptive_beam adaptive-beam.cu)
target_link_libraries(adaptive_beam PRIVATE gpu_app_common)
target_compile_definitions(adaptive_beam PRIVATE SPATIAL_THP_INPUT_BUFFERS=1)

add_library(gpu_app_common INTERFACE)

message(STATUS "PSRDADA_ROOT is ${PSRDADA_ROOT}")

target_include_directories(gpu_app_common INTERFACE 
    ${PSRDADA_ROOT}/include
)
target_compile_options(gpu_app_common INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=128,2417>)

# Opt-in: enable -march=native for host code (for example, AVX-512 non-temporal
# stores in copy_nt). Disabled by default so built binaries remain portable
# across CPU generations.
option(SPATIAL_NATIVE_ARCH "Enable -march=native for host code (ties the build to this CPU)" OFF)
option(SPATIAL_DIAGNOSTICS "Enable compile-time ingest diagnostics" OFF)
if(SPATIAL_NATIVE_ARCH)
    target_compile_options(gpu_app_common INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=native>)
endif()
if(SPATIAL_DIAGNOSTICS)
    target_compile_definitions(gpu_app_common INTERFACE SPATIAL_DIAGNOSTICS)
endif()
target_link_directories(gpu_app_common INTERFACE ${PSRDADA_ROOT}/lib)

# File capabilities (used by RAW_PACKET ibverbs) make the dynamic loader ignore
# LD_LIBRARY_PATH. Derive normal runtime locations from this build; sites may
# supply additional runtime library directories at configure time.
set(SPATIAL_EXTRA_RUNTIME_LIBRARY_DIRS "" CACHE STRING
    "Additional runtime library directories for capability-bearing executables")
if(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/lib/libgsl.so.25")
    list(APPEND SPATIAL_EXTRA_RUNTIME_LIBRARY_DIRS
        "$ENV{CONDA_PREFIX}/lib")
endif()
set(SPATIAL_APP_SYSTEM_RPATH
    ${PSRDADA_ROOT}/lib
    ${SPATIAL_EXTRA_RUNTIME_LIBRARY_DIRS})
if(DEFINED ENV{CONDA_PREFIX})
    list(APPEND SPATIAL_APP_SYSTEM_RPATH
        "$ENV{CONDA_PREFIX}/lib"
        "$ENV{CONDA_PREFIX}/targets/x86_64-linux/lib")
endif()
set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib;${SPATIAL_APP_SYSTEM_RPATH}")
set_target_properties(adaptive_beam PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_RPATH}")
set(SPATIAL_APP_BUILD_RPATH
    ${SPATIAL_APP_SYSTEM_RPATH}
    ${CMAKE_BINARY_DIR}/_deps/mathdx-build
    ${CMAKE_BINARY_DIR}/_deps/ccglib-build/src
    ${CMAKE_BINARY_DIR}/_deps/tcc-build/libtcc)

# gpu-filter links the build helper. Install its companion under the same
# SONAME, with NVRTC headers located relative to the installed library.
set_target_properties(mathdx-helper-installed PROPERTIES
    OUTPUT_NAME mathdx-helper
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/runtime"
    COMPILE_DEFINITIONS "MATHDX_INCLUDE_DIR=spatial_mathdx_include_dir()")
target_compile_options(mathdx-helper-installed PRIVATE
    -include "${CMAKE_CURRENT_SOURCE_DIR}/mathdx-install-path.hpp")
target_link_libraries(mathdx-helper-installed PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(gpu_app_common mathdx-helper-installed)
install(TARGETS mathdx-helper-installed LIBRARY DESTINATION lib COMPONENT observing)
install(FILES "${mathdx_INCLUDE_DIR}/cufftdx.hpp"
    DESTINATION include COMPONENT observing)
install(DIRECTORY "${mathdx_INCLUDE_DIR}/cufftdx" "${mathdx_INCLUDE_DIR}/commondx"
    "${cutlass_INCLUDE_DIR}/"
    DESTINATION include COMPONENT observing)

# Preserve the fixture layout used by the reviewer script.
install(FILES
    ${PROJECT_SOURCE_DIR}/tests/tools/review_starspin.py
    ${PROJECT_SOURCE_DIR}/tests/tools/check_codif_visibility_parity.py
    ${PROJECT_SOURCE_DIR}/tests/tools/check_adaptive_detection_parity.py
    ${PROJECT_SOURCE_DIR}/tests/tools/adaptive_detection_reference.py
    DESTINATION share/starspin/examples/tests/tools COMPONENT observing)
install(FILES ${PROJECT_SOURCE_DIR}/tests/fixtures/codif_synthetic.pcap
    DESTINATION share/starspin/examples/tests/fixtures COMPONENT observing)

target_link_libraries(gpu_app_common INTERFACE
    spatial CUDA::cudart cuda cutensor HighFive::HighFive
    spdlog::spdlog ccglib tcc filter argparse
    ${CASACORE_LIBRARIES} redis++ hiredis CUDA::cufft
    CUDA::cusolver nlohmann_json::nlohmann_json psrdada
)

target_compile_definitions(gpu_app_common INTERFACE
    NUMBER_BEAMS=${NUMBER_BEAMS}
    NR_OBSERVING_FINE_CHANNELS=${NR_OBSERVING_FINE_CHANNELS}
    NR_OBSERVING_FINE_CHANNEL_EDGE_TRIM=${NR_OBSERVING_FINE_CHANNEL_EDGE_TRIM}
)

# Link libibverbs when found at configure time (HAVE_IBVERBS).
if(IBVERBS_LIBRARY AND IBVERBS_INCLUDE_DIR)
    target_link_libraries(gpu_app_common INTERFACE ${IBVERBS_LIBRARY})
endif()

# starspin target grid: 1-4 FPGA sources across even coarse channel counts.
# Keep the default set small so routine builds do not compile excessive CUDA
# specializations; override via STARSPIN_CHANNEL_COUNTS (even counts 8..330).
set(STARSPIN_CHANNEL_COUNTS "8;16;24;32;40;48;56;64;72;80" CACHE STRING
    "Even coarse channel counts (8..330) for starspin targets")
foreach(NR_CHANNELS IN LISTS STARSPIN_CHANNEL_COUNTS)
    if(NOT NR_CHANNELS MATCHES "^[0-9]+$")
        message(FATAL_ERROR "Invalid starspin channel count: ${NR_CHANNELS}")
    endif()
    math(EXPR _STARSPIN_CHANNEL_ODD "${NR_CHANNELS} % 2")
    if(NR_CHANNELS LESS 8 OR NR_CHANNELS GREATER 330 OR _STARSPIN_CHANNEL_ODD)
        message(FATAL_ERROR "starspin channel counts must be even and between 8 and 330: ${NR_CHANNELS}")
    endif()
endforeach()
list(REMOVE_DUPLICATES STARSPIN_CHANNEL_COUNTS)
set(_STARSPIN_TARGETS)
foreach(NR_FPGAS 1 2 3 4)
    foreach(NR_CHANNELS IN LISTS STARSPIN_CHANNEL_COUNTS)
        set(SW_TARGET "starspin_${NR_FPGAS}_${NR_CHANNELS}")
        math(EXPR _NR_RECEIVERS "${NR_FPGAS} * ${NR_OBSERVING_RECEIVERS_PER_PACKET}")
        set(_ACTIVE_RECEIVERS ${_NR_RECEIVERS})
        if(NR_FPGAS EQUAL 4 AND NR_CHANNELS GREATER_EQUAL 40)
            # Four-FPGA wide-band observing uses a canonical stream map that
            # places four disconnected receiver slots last, so TCC correlates
            # the 36 connected receivers directly.
            set(_ACTIVE_RECEIVERS 36)
        endif()
        add_executable(${SW_TARGET} ${PROJECT_SOURCE_DIR}/apps/starspin.cu)
        target_link_libraries(${SW_TARGET} PRIVATE gpu_app_common)
        # File capabilities (cap_net_raw) ignore LD_LIBRARY_PATH, so embed the
        # build runtime paths needed by starspin executables.
        set_target_properties(${SW_TARGET} PROPERTIES BUILD_RPATH
            "${SPATIAL_APP_BUILD_RPATH}")
        target_compile_definitions(${SW_TARGET} PRIVATE
            NR_OBSERVING_FPGA_SOURCES=${NR_FPGAS}
            NR_OBSERVING_CHANNELS=${NR_CHANNELS}
            NR_OBSERVING_ACTIVE_RECEIVERS=${_ACTIVE_RECEIVERS}
            SPATIAL_THP_INPUT_BUFFERS=1
        )
        if(NR_FPGAS EQUAL 4 AND NR_CHANNELS GREATER_EQUAL 54)
            # High-rate four-FPGA targets use per-NIC rings, direct workers,
            # and batched watermark updates. Enable SPATIAL_NATIVE_ARCH=ON to
            # also compile host copy paths with -march=native.
            target_compile_definitions(${SW_TARGET} PRIVATE
                SPATIAL_PER_NIC_RING=1
                SPATIAL_PER_NIC_RING_SLOTS=1536
                SPATIAL_DIRECT_NIC_WORKERS=1
                SPATIAL_BATCH_PACKET_WATERMARKS=1)
        endif()
        if(NR_FPGAS EQUAL 4 AND NR_CHANNELS GREATER_EQUAL 48)
            target_compile_definitions(${SW_TARGET} PRIVATE
                SPATIAL_STARSPIN_WORKER_THREADS=4
                SPATIAL_PROCESSOR_BATCH_SIZE=256
            )
        endif()
        list(APPEND _STARSPIN_TARGETS ${SW_TARGET})
    endforeach()

    # Eight incoming FPGA channels with no fine PFB channelization.
    set(COARSE_TARGET "starspin_${NR_FPGAS}_8_coarse")
    add_executable(${COARSE_TARGET} ${PROJECT_SOURCE_DIR}/apps/starspin.cu)
    target_link_libraries(${COARSE_TARGET} PRIVATE gpu_app_common)
    set_target_properties(${COARSE_TARGET} PROPERTIES BUILD_RPATH
        "${SPATIAL_APP_BUILD_RPATH}")
    target_compile_definitions(${COARSE_TARGET} PRIVATE
        NR_OBSERVING_FPGA_SOURCES=${NR_FPGAS}
        NR_OBSERVING_CHANNELS=8
        SPATIAL_STARSPIN_COARSE_ONLY=1
        SPATIAL_THP_INPUT_BUFFERS=1)
    list(APPEND _STARSPIN_TARGETS ${COARSE_TARGET})
endforeach()


add_executable(pulsar_fold ${PROJECT_SOURCE_DIR}/apps/pulsar-fold.cu)
target_link_libraries(pulsar_fold PRIVATE gpu_app_common)

# Fixed four-FPGA, 40-coarse-channel pulsar target using the configured fine
# PFB. Kept separate from the cache-configured pulsar_fold target so CMake
# cache changes do not alter its channel or FPGA dimensions.
add_executable(pulsar_fold_4_40 ${PROJECT_SOURCE_DIR}/apps/pulsar-fold.cu)
target_link_libraries(pulsar_fold_4_40 PRIVATE gpu_app_common)
target_compile_definitions(pulsar_fold_4_40 PRIVATE
    NR_OBSERVING_FPGA_SOURCES=4
    NR_OBSERVING_CHANNELS=40
    NR_OBSERVING_PADDED_RECEIVERS=64
)
set_target_properties(pulsar_fold_4_40 PROPERTIES BUILD_RPATH
    "${SPATIAL_APP_BUILD_RPATH}")

# Four-FPGA, 24-coarse-channel complex-voltage pulsar target.
add_executable(pulsar_fold_4_24 ${PROJECT_SOURCE_DIR}/apps/pulsar-fold.cu)
target_link_libraries(pulsar_fold_4_24 PRIVATE gpu_app_common)
target_compile_definitions(pulsar_fold_4_24 PRIVATE
    NR_OBSERVING_FPGA_SOURCES=4
    NR_OBSERVING_CHANNELS=24
    NR_OBSERVING_PADDED_RECEIVERS=64
)
set_target_properties(pulsar_fold_4_24 PROPERTIES BUILD_RPATH
    "${SPATIAL_APP_BUILD_RPATH}")

# Four-FPGA, 40-coarse-channel detected Stokes-I pulsar target (|X|^2 + |Y|^2
# after complex fine-channel calibration and coherent beamforming).
add_executable(pulsar_fold_intensity_4_40 ${PROJECT_SOURCE_DIR}/apps/pulsar-fold.cu)
target_link_libraries(pulsar_fold_intensity_4_40 PRIVATE gpu_app_common)
target_compile_definitions(pulsar_fold_intensity_4_40 PRIVATE
    NR_OBSERVING_FPGA_SOURCES=4
    NR_OBSERVING_CHANNELS=40
    NR_OBSERVING_PADDED_RECEIVERS=64
    PULSAR_DADA_DETECTED_INTENSITY=1
)
set_target_properties(pulsar_fold_intensity_4_40 PROPERTIES BUILD_RPATH
    "${SPATIAL_APP_BUILD_RPATH}")

# Four-FPGA, 24-coarse-channel detected-intensity pulsar target.
add_executable(pulsar_fold_intensity_4_24 ${PROJECT_SOURCE_DIR}/apps/pulsar-fold.cu)
target_link_libraries(pulsar_fold_intensity_4_24 PRIVATE gpu_app_common)
target_compile_definitions(pulsar_fold_intensity_4_24 PRIVATE
    NR_OBSERVING_FPGA_SOURCES=4
    NR_OBSERVING_CHANNELS=24
    NR_OBSERVING_PADDED_RECEIVERS=64
    PULSAR_DADA_DETECTED_INTENSITY=1
)
set_target_properties(pulsar_fold_intensity_4_24 PROPERTIES BUILD_RPATH
    "${SPATIAL_APP_BUILD_RPATH}")

# Compact four-FPGA, one-coarse-channel replay targets for DSPSR validation.
foreach(_mode voltage intensity)
    set(_target "pulsar_fold_replay_${_mode}_4_1")
    add_executable(${_target} EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/apps/pulsar-fold.cu)
    target_link_libraries(${_target} PRIVATE gpu_app_common)
    target_compile_definitions(${_target} PRIVATE
        NR_OBSERVING_FPGA_SOURCES=4
        NR_OBSERVING_CHANNELS=1
        NR_OBSERVING_PADDED_RECEIVERS=64
    )
    if(_mode STREQUAL "intensity")
        target_compile_definitions(${_target} PRIVATE PULSAR_DADA_DETECTED_INTENSITY=1)
    endif()
    set_target_properties(${_target} PROPERTIES BUILD_RPATH
        "${SPATIAL_APP_BUILD_RPATH}")
endforeach()

add_executable(pulsar_fold_intensity_4_32 ${PROJECT_SOURCE_DIR}/apps/pulsar-fold.cu)
target_link_libraries(pulsar_fold_intensity_4_32 PRIVATE gpu_app_common)
target_compile_definitions(pulsar_fold_intensity_4_32 PRIVATE
    NR_OBSERVING_FPGA_SOURCES=4
    NR_OBSERVING_CHANNELS=32
    NR_OBSERVING_PADDED_RECEIVERS=64
    PULSAR_DADA_DETECTED_INTENSITY=1
)
set_target_properties(pulsar_fold_intensity_4_32 PROPERTIES BUILD_RPATH
    "${SPATIAL_APP_BUILD_RPATH}")

install(TARGETS adaptive_beam ${_STARSPIN_TARGETS} pulsar_fold pulsar_fold_4_24 pulsar_fold_4_40
    pulsar_fold_intensity_4_24 pulsar_fold_intensity_4_32 pulsar_fold_intensity_4_40
    RUNTIME DESTINATION bin COMPONENT observing OPTIONAL)

# Register optional diagnostic, research, and benchmark targets under build/apps/.
include("${PROJECT_SOURCE_DIR}/diagnostics/targets.cmake")
include("${PROJECT_SOURCE_DIR}/research/targets.cmake")
include("${PROJECT_SOURCE_DIR}/benchmarks/targets.cmake")

set(_STANDARD_APPS
    fft_antenna_spectra beamformed_bandpass
    get_projection_matrix adaptive_beamformed_bandpass adaptive_beam
    pulsar_fold bench_capture bench_processor bench_writers bench_gpu
)
foreach(_APP IN LISTS _STANDARD_APPS)
    target_compile_definitions(${_APP} PRIVATE
        NR_OBSERVING_FPGA_SOURCES=${NR_OBSERVING_FPGA_SOURCES}
        NR_OBSERVING_CHANNELS=${NR_OBSERVING_CHANNELS}
        NR_OBSERVING_PADDED_RECEIVERS=${NR_OBSERVING_PADDED_RECEIVERS}
    )
endforeach()
