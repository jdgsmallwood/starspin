# External deployment configuration

Keep site hardware addresses, physical antenna maps, observatory coordinates,
calibration solutions, credentials, and observing records outside this
repository.

## Example and template files

The repository root provides three starter files to adapt for a site deployment:

- `config.example.json`: synthetic loopback configuration showing the JSON
  structure (`array_location`, `frequency_plan`, `antenna_positions`,
  `network_interfaces`).
- `weights_template.json`: template showing the per-channel, per-polarization,
  per-antenna complex gain schema passed via `--gains` / `--beam-weights`.
- `fine_delays_template.json`: template showing the per-antenna fractional-delay
  schema (in seconds) passed via `--fine-delays` for coarse (`NR_FINE_CHANNELS=1`)
  runs.

## Runtime options

Pass the site's JSON file via `--config-file`. Optional `antenna_mapping` maps
FPGA-ID strings to arrays of ten physical receiver IDs, using negative IDs for
disconnected receivers. Every selected FPGA must appear when `antenna_mapping`
is present; without it, outputs record logical receiver indices rather than
physical antenna IDs.

Pass `--stream-antenna-map` for explicit per-polarization wiring and canonical
receiver ordering, `--gains` for calibration gains, and `--delay-file` for
per-FPGA packet delays verified for the active FPGA boot. Four-FPGA wide-band
`starspin` targets with 36 active receivers require an explicit canonical stream
map.

Invoke the compiled applications directly with these flags; site launch scripts
and hardware control utilities belong in an external deployment repository. The
test PSRDADA header helper (`tests/tools/generate_fine_dada_header.py`) requires
`--telescope` so no observatory identity is hardcoded in the public software.

Saved HDF5 files embed the active configuration in `audit/run_manifest_json` for
provenance; inspect embedded metadata before sharing output files publicly.
