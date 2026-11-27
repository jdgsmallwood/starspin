"""Offline four-FPGA replay through the optional diagnostic binary."""

import json
import os
from pathlib import Path
import struct
import subprocess

import h5py
import numpy as np
import pytest

from tools.generate_codif_fixture import fixture_bytes


@pytest.mark.parametrize("packet_format", ["codif", "lambda"])
def test_voltage_recorder(tmp_path, packet_format):
    binary = os.environ.get("STARSPIN_VOLTAGE_BINARY")
    if not binary:
        pytest.skip("set STARSPIN_VOLTAGE_BINARY to the eight-channel diagnostic")
    binary = Path(binary).resolve(strict=True)
    # Cross a CODIF period boundary and start a fractional sample away
    # from the epoch grid. Exercise both the integer counter and the exact time.
    first_frame, second, epoch = 390600, 1, 2
    epoch_seconds = 366 * 86400  # 2001-01-01 relative to 2000-01-01
    first_ns = (epoch_seconds + second) * 10**9 + first_frame * 64 * 1080
    first_count = first_ns // 1080 if packet_format == "codif" else 987654336
    fixture = fixture_bytes(frames=1, fpgas=4)
    size = struct.unpack_from("<I", fixture, 24 + 8)[0]
    templates = []
    for index in range(32):
        start = 24 + index * (16 + size) + 16
        templates.append(bytearray(fixture[start : start + size]))
    sample = np.arange(64)[:, None]
    adc = np.arange(20)[None, :]

    def iq(frame, ch, fpga):
        real = (sample + adc + frame + 7 * ch + 11 * fpga) % 251 - 125
        return np.stack((real, -real), axis=-1).astype("i1")

    with (tmp_path / "test.pcap").open("wb") as output:
        output.write(fixture[:24])
        for frame in range(520):
            for i, packet in enumerate(templates):
                ch, fpga = divmod(i, 4)
                if (frame, ch, fpga) == (67, 2, 1):
                    continue
                raw = iq(frame, ch, fpga).tobytes()
                if packet_format == "codif":
                    period, number = divmod(first_frame + frame, 390625)
                    struct.pack_into("<II", packet, 42, number, second + period * 27)
                    packet[50] = epoch
                    packet[88:98] = bytes([0x21] * 10)
                    payload = packet[:106] + raw
                else:
                    header = struct.pack(
                        "<QIH8x", first_count + frame * 64, fpga, 110 + ch
                    )
                    scales = struct.pack("<20h", *([2, 4] * 10))
                    payload = packet[:42] + header + scales + raw
                    struct.pack_into("!H", payload, 16, len(payload) - 14)
                    struct.pack_into("!H", payload, 38, len(payload) - 34)
                output.write(struct.pack("<IIII", 0, 0, len(payload), len(payload)))
                output.write(payload)

    config = {"network_interfaces": {str(i): f"test{i}" for i in range(4)}}
    for name, value in [
        ("config", config),
        ("gains", {}),
        ("delays", dict.fromkeys(config["network_interfaces"], 0)),
    ]:
        (tmp_path / f"{name}.json").write_text(json.dumps(value))
    args = [
        str(binary),
        "-p",
        "test.pcap",
        "-i",
        "0,1,2,3",
        "-f",
        "110",
        "-c",
        "config.json",
        "-y",
        "delays.json",
        "-g",
        "gains.json",
        "--packet-format",
        packet_format,
        "--obs-length",
        "2",
        "-v",
        "out.h5",
    ]
    anchor = {"fpga_id": 0, "sample_count": first_count, "unix_ns": 1795730000000000000}
    if packet_format == "lambda":
        (tmp_path / "anchor.json").write_text(json.dumps(anchor))
        args += ["--utc-anchor", "anchor.json"]
    streams = np.arange(80)
    if packet_format == "codif":
        # Non-adjacent raw slots and both polarizations mixed across FPGAs.
        streams = np.delete(streams, [1, 7, 22, 24, 43, 48, 66, 79])
        entries = {str(i): {"streams": []} for i in range(4)}
        for raw in range(80):
            index = np.flatnonzero(streams == raw)
            ant, pol = divmod(int(index[0]), 2) if len(index) else (-1, 0)
            entries[str(raw // 20)]["streams"].append(
                {"stream": raw % 20, "antenna_id": ant, "polarization": pol}
            )
        (tmp_path / "streams.json").write_text(json.dumps({"fpgas": entries}))
        args += ["--stream-antenna-map", "streams.json"]
    subprocess.run(args, cwd=tmp_path, check=True, timeout=120)
    with h5py.File(tmp_path / "out.h5") as f:
        if packet_format == "lambda":
            assert json.loads(f.attrs["utc_anchor_json"]) == anchor
        assert f.attrs["finished"] == 1
        assert f.attrs["writer_overflow"] == 0
        assert f.attrs["blocks_written"] == 2
        assert f.attrs["sample_interval_ns"] == 1080
        np.testing.assert_array_equal(
            f["first_sample"][:], [first_count, first_count + 256 * 64]
        )
        for b in range(2):
            for ch in range(8):
                arrived = f["arrived"][b, ch]
                valid = np.ones_like(arrived)
                if b == 0 and ch == 2:
                    valid[67, 1] = 0
                np.testing.assert_array_equal(arrived, valid)
                timing = f["packet_time"][b, ch]
                for p in range(256):
                    frame = b * 256 + p
                    for fpga in range(4):
                        if not valid[p, fpga]:
                            assert np.all(timing[p, fpga] == np.iinfo("u8").max)
                            continue
                        assert timing[p, fpga, 0] == first_count + frame * 64
                        ns = (
                            first_ns + frame * 64 * 1080
                            if packet_format == "codif"
                            else np.iinfo("u8").max
                        )
                        assert int(timing[p, fpga, 1]) == ns

        np.testing.assert_array_equal(f["raw_stream_index"], streams)
        np.testing.assert_array_equal(f["raw_fine_bin"], np.arange(3, 30))
        np.testing.assert_allclose(np.diff(f["frequency_hz"]), 781250 / 27)
        assert f.attrs["fine_sample_interval_ns"] == 34560
        assert f.attrs["fine_centre_offset_ns"] == -242460

        # Compute the 16-tap PFB independently across the block boundary.
        # These coefficients follow the gpu-filter prototype used in the
        # correlator parity test. The FFT reference runs one stream at a time.
        import sys

        sys.path.insert(0, str(Path(__file__).parent / "tools"))
        from check_codif_visibility_parity import pfb_coefficients

        taps = pfb_coefficients()
        for ch in range(8):
            valid = f["fine_valid"][:, ch].reshape(1024, 4).astype(bool)
            expected = np.ones((1024, 4), dtype=bool)
            expected[:15] = False
            if ch == 2:
                expected[134:151, 1] = False
            np.testing.assert_array_equal(valid, expected)
            quantized = f["iq"][:, ch].reshape(1024, len(streams), 27, 2)
            scales = f["scale"][:, ch].reshape(64, len(streams))
            for col, src in enumerate(streams):
                fpga, adc_index = divmod(src, 20)
                time = np.arange(32768)
                real = (
                    time % 64 + adc_index + time // 64 + 7 * ch + 11 * fpga
                ) % 251 - 125
                raw = real * (1 - 1j) * (4 if adc_index % 2 else 2)
                groups = np.pad(raw, (480, 0)).reshape(-1, 32)
                filtered = sum(groups[i : i + 1024] * tap for i, tap in enumerate(taps))
                fine = np.fft.fftshift(np.fft.fft(filtered, axis=1), axes=1)[:, 3:30]
                fine[~valid[:, fpga]] = 0
                values = np.stack((fine.real, fine.imag), axis=-1)
                step = scales[:, col]
                np.testing.assert_allclose(
                    step,
                    np.max(np.abs(values.reshape(64, 16, 27, 2)), axis=(1, 2, 3)) / 127,
                    rtol=1e-5,
                    atol=1e-5,
                )
                step = np.repeat(step, 16)[:, None, None]
                assert np.all(
                    np.abs(quantized[:, col] * step - values) <= 0.501 * step + 1e-3
                )
