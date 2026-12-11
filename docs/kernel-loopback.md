# Kernel UDP capture on loopback

This two-process test runs a local UDP packet sender against `starspin`'s Linux
kernel socket backend (`KernelSocketPacketCapture`). It exercises UDP reception,
`recvmmsg`, the receive ring, packet reassembly, GPU correlation, and HDF5
output over loopback without requiring a physical NIC or `libibverbs`. The
sender strips Ethernet/IP/UDP headers from the synthetic CODIF fixture and
advances frame counters on each repeat, using unity gains, zero delays, and
source ID zero from `127.0.0.1`.

Build `starspin_1_8` following the [reviewer guide](reviewer-guide.md), then
start an isolated container:

```bash
docker run --rm --name starspin-loopback --network none --gpus all -it \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD":/workspace \
  -w /workspace starspin-dev bash
```

Inside the container, create a fresh output directory and start the receiver:

```bash
mkdir build/udp-live
cd build/udp-live
printf '%s\n' '{"frequency_plan":{"base_frequency_hz":0,"channel_bandwidth_hz":781250}}' > config.json
printf '%s\n' '{}' > gains.json
printf '%s\n' '{}' > eigenvalues.json
printf '%s\n' '{"0":0}' > delays.json
../apps/starspin_1_8 --packet-format codif --capture-backend kernel \
  -i lo -f 110 -c config.json -g gains.json -e eigenvalues.json \
  --delay-file delays.json -v visibilities.hdf5 \
  --accumulation-length 4 --obs-length 30 2>&1 | tee receiver.log
```

Once the receiver prints `Setup completed. Ready to receive!`, send packets from
a second host terminal:

```bash
docker exec -w /workspace starspin-loopback \
  python3 tests/tools/send_codif_fixture.py --packets 100000 --pps 5000
```

Adjust the container name and build directory if yours differ. The sender is
restricted to loopback, and `--pps` paces fixture-sized bursts within Python's
sleep resolution. Compare the sent packet count against the receiver's
`Received`, `Processed`, `Missing`, `Discarded`, and `NICDrops` counters, and
inspect `vis_missing_nums` in `visibilities.hdf5`. Shutdown may leave an
incomplete final processing block. This smoke test validates the kernel socket
path only; physical-NIC throughput and astronomical calibration require live
hardware tests.
