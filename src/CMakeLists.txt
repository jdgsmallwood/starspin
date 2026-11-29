# Compile pointing.cpp as a host C++ object library separate from CUDA targets
# so its CasaCore measures headers match the linked CasaCore ABI.
add_library(pointing OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/pointing.cpp)
target_include_directories(pointing PRIVATE ${PROJECT_SOURCE_DIR}/include)
if(CASACORE_INCLUDE_DIR AND NOT CASACORE_INCLUDE_DIR STREQUAL "/usr/include")
  target_include_directories(pointing PRIVATE ${CASACORE_INCLUDE_DIR})
endif()
target_link_libraries(pointing PRIVATE ${CASACORE_LIBRARIES})
set_target_properties(pointing PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(spatial STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/spatial.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/spatial.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/tensor.cpp
  $<TARGET_OBJECTS:pointing>
)

target_link_libraries(
  spatial
  PRIVATE cusolver cuda cudart cublas tcc filter CUDA::cudart ccglib pcap cutensor
          HighFive::HighFive spdlog::spdlog ${CASACORE_LIBRARIES}
  PUBLIC nlohmann_json::nlohmann_json
)

target_include_directories(
  spatial
  PUBLIC
    ${PROJECT_SOURCE_DIR}/extern/tcc
    ${PROJECT_SOURCE_DIR}/extern/libpcap
    ${PROJECT_SOURCE_DIR}/extern/cudawrappers/include
    ${PROJECT_SOURCE_DIR}/extern/spdlog/include
    ${PROJECT_SOURCE_DIR}/include
    ${PSRDADA_ROOT}/include
)

target_link_directories(spatial PRIVATE ${PSRDADA_ROOT}/lib)

set_target_properties(spatial PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
