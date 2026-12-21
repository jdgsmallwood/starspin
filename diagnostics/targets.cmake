add_executable(udp_sender EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/diagnostics/udp_sender.cpp)
target_include_directories(udp_sender PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(udp_sender PRIVATE pcap spdlog::spdlog)

add_executable(capture_delay_samples EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/diagnostics/capture_delay_samples.cu)
add_library(delay_correlation SHARED EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/diagnostics/delay_correlation.cu)
target_link_libraries(delay_correlation PRIVATE CUDA::cudart CUDA::cufft)
target_include_directories(capture_delay_samples PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(capture_delay_samples PRIVATE pcap argparse spdlog::spdlog tcc nlohmann_json::nlohmann_json)
set_target_properties(capture_delay_samples PROPERTIES BUILD_RPATH "${SPATIAL_APP_BUILD_RPATH}")
if(IBVERBS_LIBRARY AND IBVERBS_INCLUDE_DIR)
    target_link_libraries(capture_delay_samples PRIVATE ${IBVERBS_LIBRARY})
endif()

add_executable(fft_antenna_spectra EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/diagnostics/fft_antenna_spectra.cu)
target_link_libraries(fft_antenna_spectra PRIVATE gpu_app_common)

add_executable(pointing_enu EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/diagnostics/pointing_enu.cpp
    $<TARGET_OBJECTS:pointing>)
target_include_directories(pointing_enu PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(pointing_enu PRIVATE ${CASACORE_LIBRARIES})

install(TARGETS pointing_enu capture_delay_samples fft_antenna_spectra udp_sender
    RUNTIME DESTINATION bin COMPONENT diagnostics OPTIONAL EXCLUDE_FROM_ALL)
install(TARGETS delay_correlation LIBRARY DESTINATION lib COMPONENT diagnostics OPTIONAL EXCLUDE_FROM_ALL)

set(NR_VOLTAGE_PACKET_BUFFERS "64" CACHE STRING "Host assembly buffers for the eight-channel voltage recorder")
add_executable(record_voltages_4_8 EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/diagnostics/record_voltages.cu)
target_compile_definitions(record_voltages_4_8 PRIVATE NR_VOLTAGE_PACKET_BUFFERS=${NR_VOLTAGE_PACKET_BUFFERS})
target_link_libraries(record_voltages_4_8 PRIVATE gpu_app_common)
set_target_properties(record_voltages_4_8 PROPERTIES BUILD_RPATH "${SPATIAL_APP_BUILD_RPATH}")
install(TARGETS record_voltages_4_8 RUNTIME DESTINATION bin COMPONENT diagnostics OPTIONAL EXCLUDE_FROM_ALL)
