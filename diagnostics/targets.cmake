add_executable(udp_sender EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/diagnostics/udp_sender.cpp)
target_link_libraries(udp_sender PRIVATE pcap spdlog::spdlog)

# Raw-frame pcap replay over a libibverbs send QP, for testing
# LibibverbsPacketCapture/LibibverbsGpuDirectPacketCapture end to end (send
# via ibverbs, receive via ibverbs) -- see the file's header comment. Prints
# a friendly error and exits if built without libibverbs, matching the
# capture-side backend's own --capture-backend=ibverbs error message.
add_executable(ibverbs_pcap_sender EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/diagnostics/ibverbs_pcap_sender.cpp)
# The ibverbs sender includes the GPUDirect relocation kernel and its CUDA
# launch syntax through libibverbs.hpp, so this .cpp source must be compiled
# by nvcc rather than the host C++ compiler.
set_source_files_properties(${PROJECT_SOURCE_DIR}/diagnostics/ibverbs_pcap_sender.cpp
    PROPERTIES LANGUAGE CUDA)
target_include_directories(ibverbs_pcap_sender PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ibverbs_pcap_sender PRIVATE pcap argparse spdlog::spdlog tcc)
if(IBVERBS_LIBRARY AND IBVERBS_INCLUDE_DIR)
    target_link_libraries(ibverbs_pcap_sender PRIVATE ${IBVERBS_LIBRARY})
endif()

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

install(TARGETS pointing_enu capture_delay_samples fft_antenna_spectra udp_sender ibverbs_pcap_sender
    RUNTIME DESTINATION bin COMPONENT diagnostics OPTIONAL EXCLUDE_FROM_ALL)
install(TARGETS delay_correlation LIBRARY DESTINATION lib COMPONENT diagnostics OPTIONAL EXCLUDE_FROM_ALL)

add_executable(record_voltages_4_8 EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/diagnostics/record_voltages.cu)
target_link_libraries(record_voltages_4_8 PRIVATE gpu_app_common)
set_target_properties(record_voltages_4_8 PROPERTIES BUILD_RPATH "${SPATIAL_APP_BUILD_RPATH}")
install(TARGETS record_voltages_4_8 RUNTIME DESTINATION bin COMPONENT diagnostics OPTIONAL EXCLUDE_FROM_ALL)
