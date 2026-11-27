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
    subprocess.run(args, cwd=tmp_path, check=True, timeout=60)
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
                data = f["iq"][b, ch]
                scales = f["scale"][b, ch]
                for p in range(256):
                    frame = b * 256 + p
                    for fpga in range(4):
                        if not valid[p, fpga]:
                            assert np.all(timing[p, fpga] == np.iinfo("u8").max)
                            assert not data[p, fpga].any() and not scales[p, fpga].any()
                            continue
                        assert timing[p, fpga, 0] == first_count + frame * 64
                        ns = (
                            first_ns + frame * 64 * 1080
                            if packet_format == "codif"
                            else np.iinfo("u8").max
                        )
                        assert int(timing[p, fpga, 1]) == ns
                        np.testing.assert_array_equal(
                            data[p, fpga].reshape(64, 20, 2), iq(frame, ch, fpga)
                        )
                        np.testing.assert_array_equal(scales[p, fpga], [[2, 4]] * 10)
