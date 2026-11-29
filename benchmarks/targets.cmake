# Full-array adaptive beamforming benchmark sized for one GPU buffer on 8 GiB devices.
add_executable(bench_adaptive_beam_4_40 EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/apps/adaptive-beam.cu)
target_link_libraries(bench_adaptive_beam_4_40 PRIVATE gpu_app_common)
target_compile_definitions(bench_adaptive_beam_4_40 PRIVATE
    NR_OBSERVING_FPGA_SOURCES=4 NR_OBSERVING_CHANNELS=40
    NR_OBSERVING_PADDED_RECEIVERS=64 SPATIAL_ADAPTIVE_BUFFERS=1
    SPATIAL_THP_INPUT_BUFFERS=1)

foreach(NR_CHANNELS 56 64 72 80)
    add_executable(bench_starspin_pipeline_${NR_CHANNELS}_thp EXCLUDE_FROM_ALL
        ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_starspin_pipeline.cu)
    target_link_libraries(bench_starspin_pipeline_${NR_CHANNELS}_thp PRIVATE gpu_app_common)
    target_compile_definitions(bench_starspin_pipeline_${NR_CHANNELS}_thp PRIVATE
        NR_OBSERVING_CHANNELS=${NR_CHANNELS}
        SPATIAL_THP_INPUT_BUFFERS=1
        SPATIAL_THP_OUTPUT_BUFFERS=1)
endforeach()

# Compare the 40-channel starspin GPU path with 28 and 27 retained fine bins
# at the same integration cadence, independent of packet capture and HDF5.
foreach(NR_LOWER_EXTRA_TRIM 0 1)
    math(EXPR NR_RETAINED_FINE "28 - ${NR_LOWER_EXTRA_TRIM}")
    add_executable(bench_starspin_pipeline_40_${NR_RETAINED_FINE} EXCLUDE_FROM_ALL
        ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_starspin_pipeline.cu)
    target_link_libraries(bench_starspin_pipeline_40_${NR_RETAINED_FINE}
        PRIVATE gpu_app_common)
    target_compile_definitions(bench_starspin_pipeline_40_${NR_RETAINED_FINE} PRIVATE
        NR_OBSERVING_CHANNELS=40
        NR_OBSERVING_FINE_CHANNEL_LOWER_EXTRA_TRIM=${NR_LOWER_EXTRA_TRIM}
        SPATIAL_THP_INPUT_BUFFERS=1
        SPATIAL_THP_OUTPUT_BUFFERS=1)
endforeach()

# Isolate weights-only GPU work from packet parsing and voltage writing.
add_executable(bench_weights_pipeline_40 EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_weights_pipeline.cu)
target_link_libraries(bench_weights_pipeline_40 PRIVATE gpu_app_common)
target_compile_definitions(bench_weights_pipeline_40 PRIVATE
    NR_OBSERVING_CHANNELS=40 SPATIAL_THP_INPUT_BUFFERS=1)

# Isolated starspin HDF5 visibility writer throughput benchmark.
add_executable(bench_starspin_vis_writer EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_starspin_vis_writer.cu)
target_link_libraries(bench_starspin_vis_writer PRIVATE gpu_app_common)

# End-to-end CPU ingest benchmark: executes packet capture and assembly and
# releases completed host buffers without GPU submission.
foreach(NR_CHANNELS IN LISTS STARSPIN_CHANNEL_COUNTS)
    set(CAPTURE_ONLY_TARGET "starspin_4_${NR_CHANNELS}_capture_only")
    add_executable(${CAPTURE_ONLY_TARGET} EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/apps/starspin.cu)
    target_link_libraries(${CAPTURE_ONLY_TARGET} PRIVATE gpu_app_common)
    set_target_properties(${CAPTURE_ONLY_TARGET} PROPERTIES BUILD_RPATH
        "${SPATIAL_APP_BUILD_RPATH}")
    target_compile_definitions(${CAPTURE_ONLY_TARGET} PRIVATE
        NR_OBSERVING_FPGA_SOURCES=4
        NR_OBSERVING_CHANNELS=${NR_CHANNELS}
        NR_OBSERVING_ACTIVE_RECEIVERS=36
        SPATIAL_CAPTURE_ONLY=1
        SPATIAL_THP_INPUT_BUFFERS=1)
    if(NR_CHANNELS GREATER_EQUAL 54)
        target_compile_definitions(${CAPTURE_ONLY_TARGET} PRIVATE
            SPATIAL_STARSPIN_WORKER_THREADS=4
            SPATIAL_PROCESSOR_BATCH_SIZE=256
            SPATIAL_PER_NIC_RING=1
            SPATIAL_PER_NIC_RING_SLOTS=1536
            SPATIAL_DIRECT_NIC_WORKERS=1
            SPATIAL_BATCH_PACKET_WATERMARKS=1)
    elseif(NR_CHANNELS GREATER_EQUAL 48)
        target_compile_definitions(${CAPTURE_ONLY_TARGET} PRIVATE
            SPATIAL_STARSPIN_WORKER_THREADS=4
            SPATIAL_PROCESSOR_BATCH_SIZE=256)
    endif()
endforeach()

add_executable(bench_starspin_ibverbs EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_starspin_ibverbs.cu)
target_link_libraries(bench_starspin_ibverbs PRIVATE gpu_app_common)
set_target_properties(bench_starspin_ibverbs PROPERTIES BUILD_RPATH "${SPATIAL_APP_BUILD_RPATH}")

# Component microbenchmark binaries.
add_executable(bench_capture EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_capture.cu)
target_link_libraries(bench_capture PRIVATE gpu_app_common)

add_executable(bench_processor EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_processor.cu)
target_include_directories(bench_processor PRIVATE ${PROJECT_SOURCE_DIR}/tests/support)
target_link_libraries(bench_processor PRIVATE gpu_app_common)
# Enable native CPU ISA for microbenchmarking copy_nt on the build host.
target_compile_options(bench_processor PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=native>)

add_executable(bench_writers EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_writers.cu)
target_link_libraries(bench_writers PRIVATE gpu_app_common)

add_executable(bench_gpu EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_gpu.cu)
target_link_libraries(bench_gpu PRIVATE gpu_app_common)

add_executable(bench_starspin_h2d EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_starspin_h2d.cu)
target_link_libraries(bench_starspin_h2d PRIVATE CUDA::cudart)

foreach(NR_CHANNELS IN ITEMS 48 54)
    add_executable(bench_starspin_pipeline_${NR_CHANNELS} EXCLUDE_FROM_ALL
        ${PROJECT_SOURCE_DIR}/benchmarks/native/bench_starspin_pipeline.cu)
    target_link_libraries(bench_starspin_pipeline_${NR_CHANNELS} PRIVATE gpu_app_common)
    target_compile_definitions(bench_starspin_pipeline_${NR_CHANNELS} PRIVATE
        NR_OBSERVING_CHANNELS=${NR_CHANNELS})
endforeach()
