#pragma once

#include <cuda_runtime.h>

// Capture failures leave the stream usable for the caller's eager fallback.
template <typename EnqueueFn>
bool capture_cuda_graph(cudaStream_t stream, EnqueueFn &&enqueue,
                        cudaGraphExec_t &exec_out) {
  if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) !=
      cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  bool enqueue_ok = true;
  try {
    enqueue();
  } catch (...) {
    enqueue_ok = false;
  }
  cudaGraph_t graph = nullptr;
  const auto end_error = cudaStreamEndCapture(stream, &graph);
  if (!enqueue_ok || end_error != cudaSuccess || graph == nullptr) {
    if (graph)
      cudaGraphDestroy(graph);
    cudaGetLastError();
    return false;
  }
  cudaGraphExec_t exec = nullptr;
  const auto instantiate_error = cudaGraphInstantiateWithFlags(&exec, graph, 0);
  cudaGraphDestroy(graph);
  if (instantiate_error != cudaSuccess || exec == nullptr) {
    if (exec)
      cudaGraphExecDestroy(exec);
    cudaGetLastError();
    return false;
  }
  exec_out = exec;
  return true;
}
