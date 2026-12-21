// Test-only HDF5 interposer. Inject faults after exercising the real GPU path.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <hdf5.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

herr_t H5Dwrite(hid_t dataset, hid_t type, hid_t memory, hid_t file,
                hid_t props, const void *data) {
  static unsigned iq_calls, scale_calls, timing_calls;
  char name[64];
  H5Iget_name(dataset, name, sizeof(name));
  const char *fault = getenv("VOLTAGE_WRITE_FAULT");
  if (fault && strcmp(name, "/iq") == 0) {
    ++iq_calls;
    if (iq_calls == 2 && strcmp(fault, "iq") == 0)
      return -1;
    if (iq_calls == 1 && strcmp(fault, "pause") == 0)
      usleep(50000);
    if (iq_calls == 1 && strcmp(fault, "overflow") == 0) {
      char release;
      if (read(atoi(getenv("VOLTAGE_RELEASE_FD")), &release, 1) != 1)
        return -1;
    }
  }
  // The second block's I/Q has already been written when its scale fails.
  if (fault && strcmp(fault, "error") == 0 && strcmp(name, "/scale") == 0 &&
      ++scale_calls == 2)
    return -1;
  // All eight channels share one timestamp write per block. Fail before
  // the second I/Q write and check that only the first block is committed.
  if (fault && strcmp(fault, "metadata") == 0 &&
      strcmp(name, "/packet_time") == 0 && ++timing_calls == 2)
    return -1;
  typedef herr_t (*write_fn)(hid_t, hid_t, hid_t, hid_t, hid_t, const void *);
  write_fn real_write = (write_fn)dlsym(RTLD_NEXT, "H5Dwrite");
  return real_write(dataset, type, memory, file, props, data);
}
