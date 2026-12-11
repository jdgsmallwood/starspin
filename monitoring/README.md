# Optional starspin monitoring

`starspin` can publish sampled visibility products, capture counters, and Linux
host/process utilization to Redis for display in a provisioned Grafana
dashboard. Monitoring is **disabled by default**. Redis is optional and never
blocks starting, running, or stopping the correlator; scientific output is
written to HDF5.

## Start

From the repository root:

```sh
docker compose -f monitoring/compose.yaml up -d
```

Open <http://127.0.0.1:3001/d/starspin-monitor>. Add these flags to a `starspin`
command:

```sh
--monitor --monitor-port 6380
```

The Compose stack uses host ports **6380** and **3001** so it can coexist with
another Redis or Grafana instance. Override with `STARSPIN_REDIS_PORT` and
`STARSPIN_GRAFANA_PORT` when starting Compose and match `--monitor-port`. When
running `starspin` inside Docker on Linux, use host networking to reach the
published localhost Redis port. The dashboard allows read-only anonymous access
and binds both ports to localhost; for remote viewing, forward port 3001 over an
SSH tunnel (for example `ssh -L 3001:127.0.0.1:3001 observing-server`).

Stop the stack with:

```sh
docker compose -f monitoring/compose.yaml down
```

Redis persistence is disabled, so stopping the stack clears monitoring history
without affecting `starspin` or HDF5 output. Grafana re-provisions its dashboard
and data source on startup. Initial image pull and Redis datasource plugin
installation require internet access.

## Options and interpretation

| Option | Default | Meaning |
| --- | --- | --- |
| `--monitor` | off | Enable monitoring |
| `--monitor-host` | `127.0.0.1` | Numeric IPv4/IPv6 address (DNS lookups are avoided during shutdown) |
| `--monitor-port` | `6379` | Use `6380` for the supplied Compose stack |
| `--monitor-interval` | `5` | Seconds between samples (finite, at least 1 s) |
| `--monitor-baselines` | `sampled` | Up to 8 fixed cross-receiver pairs, or up to 16 comma-separated pairs `i:j` (`i <= j`) |
| `--monitor-waterfall` | `rx0_p0` | Input whose recent spectral history is retained |
| `--monitor-provenance` | unset | JSON observing record; unspecified verification defaults to `unverified` |

Invalid monitoring settings disable monitoring with a warning while leaving the
correlator running; command-line syntax errors still fail argument parsing. A
positive `frequency_plan.channel_bandwidth_hz` in the configuration JSON is
required to label frequency axes. Physical antenna IDs and receiver mappings
appear in the observation table. Baseline selections use **output receiver
indices** (rather than physical antenna numbers) and publish both parallel
polarizations for each pair. The default `sampled` mode selects up to eight
pairs evenly spaced by index through the triangular pair list of connected
output receivers (up to 16 spectra), fixed for the run; pass
`--monitor-baselines 0:1,0:2` to select specific pairs.

Power spectra and band-mean power are raw accumulated correlations in native
sample units (uncalibrated flux, unnormalized by integration duration, and
uncorrected for missing packets). Spectra average adjacent complex channels into
at most 256 bins, taking phase after complex averaging. Finite bins from partial
integrations are displayed alongside the integration-level missing-packet
percentage (packet loss is tracked per integration, not per input). Entirely
missing integrations, unused canonical inputs, non-finite values, and
zero-amplitude phases are marked invalid.

Because the Grafana Redis plugin mishandles JSON null entries, spectral arrays
encode invalid measurements as `"NaN"` strings that dashboard transforms parse
into numeric `NaN`. The waterfall retains up to 120 sampled integrations for the
input chosen by `--monitor-waterfall` at launch; the dashboard's Input selector
switches the current spectrum and power history across all inputs.

Scalar histories retain 24 hours, and run keys expire after 24 hours without
updates. The Compose Redis instance enforces a 256 MiB memory limit and rejects
writes when full while correlation continues. The monitor mailbox holds one
pending batch (at most 16 MiB). Each run writes under a unique timestamp/PID
namespace and updates `starspin:latest`; refresh the dashboard after starting a
new run, or select an earlier retained run via the `var-run` URL parameter.

The time axis uses sampling/publication wall-clock time, while integration start
and end sample counters are recorded separately. Inspect the last-monitor-update
panel before reading other panels because cached ages stop advancing once
publishing stops (updates older than 15 s are stale at the 5 s cadence). Output
age measures the last HDF5 dataset write rather than an `fsync` completion.
`pipeline_runs_queued` is cumulative, whereas `pipeline_backlog` estimates the
current CPU feeder queue excluding submitted GPU work. Capture counters refresh
every five seconds even when spectra use a shorter interval.

Per-core CPU percentages come from `/proc/stat` interval deltas (excluding guest
time from double-counting). Process CPU sums all correlator threads, so values
can exceed 100% on multi-core hosts. RAM used is `MemTotal - MemAvailable`, with
process RSS and swap reported separately. Inside a container, `/proc` may report
host totals; the observation table displays cgroup v2 `cpu.max` and `memory.max`
when present (cgroup v1 limit discovery is omitted).

## Observing provenance

Supply an observing record via `--monitor-provenance` containing fields such as
`boot_verification`, `boot_id`, `delay_file`, `delay_closure`,
`closure_residual`, and `board_channel_readbacks`. Its contents are displayed as
supplied and stored in `audit/monitor_provenance_json` in HDF5 alongside the
effective delay file and delay samples.

## Failure isolation and Redis writers

The Redis worker uses 100 ms connect/socket timeouts, interruptible 1 s retry
backoff, and rate-limited warnings (at most one per 30 s). Producers never block
on Redis and overwrite stale pending batches. Shutdown drops pending monitoring
batches and interrupts active sockets, including stalled or slowly trickling
replies. Each snapshot and its sample identity are published inside a Redis
transaction so consumers cannot observe a torn snapshot. The visibility hook
copies only selected products; JSON encoding, `/proc` sampling, and Redis I/O
run off the scientific HDF5 writer thread.

`RedisEigendataWriter` and `RedisBeamFFTWriter` share this non-blocking Redis
worker. Their constructors register a setup callback executed in the worker,
recreating missing time series and compaction rules on reconnect. New eigen and
FFT aggregate series retain 24 hours, and duplicate timestamps use `LAST` on new
raw series. Both default to `127.0.0.1:6379` with optional numeric host and port
constructor arguments. Telemetry is best-effort: unavailable or overloaded Redis
can drop monitoring updates without stalling or discarding HDF5 output.

## Tests and synthetic replay

CPU monitor tests require `g++`, `libhiredis-dev`, and `nlohmann-json3-dev`:

```sh
python3 -m pytest -q tests/test_monitor.py
cmake --build build --parallel 2 --target WriterTests
./build/tests/WriterTests
```

These tests cover CPU tick arithmetic, memory parsing, spectral amplitude and
phase calculation, invalid-value handling, binning, unavailable or stalled
servers, bounded publication and shutdown, reconnection, `RedisEigendataWriter`
and `RedisBeamFFTWriter` constructors, and HDF5 write callbacks.

For a known-spectrum end-to-end stack check (no telescope or GPU required):

```sh
g++ -std=c++17 -O1 -pthread -I include tests/test_monitor.cpp -lhiredis -o /tmp/test-monitor
/tmp/test-monitor publish 6380 4
python3 monitoring/check_stack.py
```

This checks power/amplitude values, validity markers, retention, process memory,
waterfall bounds, and every dashboard backend query against the synthetic
monitor fixture.

To verify numerical correlator parity with monitoring disabled, enabled, and
pointed at an unavailable port, run the public CODIF replay:

```sh
python3 tests/tools/review_starspin.py --binary build/apps/starspin_1_8 \
  --output-dir build/monitor-off
python3 tests/tools/review_starspin.py --binary build/apps/starspin_1_8 \
  --output-dir build/monitor-on --monitor
python3 tests/tools/review_starspin.py --binary build/apps/starspin_1_8 \
  --output-dir build/monitor-absent --monitor --monitor-port 6399
```

Use fresh output directories and an unused port for the unavailable-Redis run.
After the monitored run completes, compare its published Redis snapshot against
the matching HDF5 integration (requires `h5py` and NumPy):

```sh
python3 monitoring/check_visibility_snapshot.py build/monitor-on/visibilities.hdf5
```

Synthetic replay verifies numerical correctness only; measuring live monitoring
overhead requires a calibrated observing session.
