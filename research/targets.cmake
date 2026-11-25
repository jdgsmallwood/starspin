# Observe grid: observe_{NR_FPGAS}_{NR_CHANNELS} for all combinations of
# FPGA sources (1-4) and channels (8,16,24,32,40,48).  PADDED_RECEIVERS is derived
# as the next multiple of 32 above NR_FPGAS * NR_OBSERVING_RECEIVERS_PER_PACKET.
foreach(NR_FPGAS 1 2 3 4)
    foreach(NR_CHANNELS 8 16 24 32 40 48)
        set(OBS_TARGET "observe_${NR_FPGAS}_${NR_CHANNELS}")
        math(EXPR _NR_RECEIVERS "${NR_FPGAS} * ${NR_OBSERVING_RECEIVERS_PER_PACKET}")
        math(EXPR _PADDED_RECEIVERS "(${_NR_RECEIVERS} + 31) / 32 * 32")
        list(APPEND _OBSERVE_TARGETS ${OBS_TARGET})
        add_executable(${OBS_TARGET} EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/research/observe.cu)
        target_link_libraries(${OBS_TARGET} PRIVATE gpu_app_common)
        target_compile_definitions(${OBS_TARGET} PRIVATE
            NR_OBSERVING_FPGA_SOURCES=${NR_FPGAS}
            NR_OBSERVING_CHANNELS=${NR_CHANNELS}
            NR_OBSERVING_PADDED_RECEIVERS=${_PADDED_RECEIVERS}
        )
    endforeach()
endforeach()

add_executable(beamformed_bandpass EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/research/beamformed-bandpass.cu)
target_link_libraries(beamformed_bandpass PRIVATE gpu_app_common)

add_executable(get_projection_matrix EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/research/get_projection_matrix.cu)
target_link_libraries(get_projection_matrix PRIVATE gpu_app_common)

add_executable(adaptive_beamformed_bandpass EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/research/adaptive-beamformed-bandpass.cu)
target_link_libraries(adaptive_beamformed_bandpass PRIVATE gpu_app_common)

install(TARGETS ${_OBSERVE_TARGETS} adaptive_beamformed_bandpass beamformed_bandpass
    get_projection_matrix RUNTIME DESTINATION bin COMPONENT research OPTIONAL EXCLUDE_FROM_ALL)
