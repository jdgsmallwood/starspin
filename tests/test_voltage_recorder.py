"""Offline four-FPGA replay through the optional diagnostic binary."""

import json
import os
from pathlib import Path
import struct
import subprocess
import time

import h5py
import numpy as np
import pytest

from tools.generate_codif_fixture import fixture_bytes


@pytest.fixture(scope="module")
def recording(tmp_path_factory, request):
    packet_format = request.param
    tmp_path = tmp_path_factory.mktemp("voltage_" + packet_format)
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
        real = (sample + adc + frame + 7 * ch + 11 * fpga) % 256 - 128
        imag = (5 * sample - 3 * adc + 9 * frame + ch - fpga) % 256 - 128
        if fpga == 0:
            # One positive-frequency tone and one connected, silent input.
            real[:, 0] = np.resize([120, 0, -120, 0], 64)
            imag[:, 0] = np.resize([0, 120, 0, -120], 64)
            real[:, 2] = imag[:, 2] = 0
        return np.stack((real, imag), axis=-1).astype("i1")

    with (tmp_path / "test.pcap").open("wb") as output:
        output.write(fixture[:24])
        for frame in range(520):
            for i, packet in enumerate(templates):
                ch, fpga = divmod(i, 4)
                if (frame, ch, fpga) in ((67, 2, 1), (255, 5, 2)):
                    continue
                raw = iq(frame, ch, fpga).tobytes()
                if packet_format == "codif":
                    period, number = divmod(first_frame + frame, 390625)
                    struct.pack_into("<II", packet, 42, number, second + period * 27)
                    packet[50] = epoch
                    # Independent high/low nibbles. Include exponents above
                    # eight to exercise the CODIF decoder's upper limit.
                    exponents = (np.arange(20) + frame + ch + fpga) % 11
                    exponents[0] = 0
                    packet[88:98] = (
                        (exponents[::2] | (exponents[1::2] << 4)).astype("u1").tobytes()
                    )
                    payload = packet[:106] + raw
                else:
                    header = struct.pack(
                        "<QIH8x",
                        first_count + frame * 64 + (0, 128, -192, 64)[fpga],
                        fpga,
                        110 + ch,
                    )
                    gains = ((np.arange(20) + frame + ch + fpga) % 7) - 3
                    gains[0] = 1
                    gains[-1] = -32768 if frame % 2 else 32767
                    scales = gains.astype("<i2").tobytes()
                    payload = packet[:42] + header + scales + raw
                    struct.pack_into("!H", payload, 16, len(payload) - 14)
                    struct.pack_into("!H", payload, 38, len(payload) - 34)
                output.write(struct.pack("<IIII", 0, 0, len(payload), len(payload)))
                output.write(payload)

    config = {"network_interfaces": {str(i): f"test{i}" for i in range(4)}}
    for name, value in [
        ("config", config),
        ("gains", {}),
        (
            "delays",
            dict(
                enumerate([0, 133, -199, 63] if packet_format == "lambda" else [0] * 4)
            ),
        ),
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
    return tmp_path, args, packet_format, streams, first_count, first_ns, anchor


@pytest.mark.parametrize("recording", ["codif", "lambda"], indirect=True)
def test_voltage_recorder(recording):
    tmp_path, _, packet_format, streams, first_count, first_ns, anchor = recording
    with h5py.File(tmp_path / "out.h5") as f:
        if packet_format == "lambda":
            assert json.loads(f.attrs["utc_anchor_json"]) == anchor
        offsets = [0, 128, -192, 64] if packet_format == "lambda" else [0] * 4
        residual = [0, 5, -7, -1] if packet_format == "lambda" else [0] * 4
        np.testing.assert_array_equal(f["packet_delay_samples"], offsets)
        np.testing.assert_array_equal(f["residual_delay_samples"], residual)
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
                if b == 0 and ch == 5:
                    valid[255, 2] = 0
                np.testing.assert_array_equal(arrived, valid)
                timing = f["packet_time"][b, ch]
                for p in range(256):
                    frame = b * 256 + p
                    for fpga in range(4):
                        if not valid[p, fpga]:
                            assert np.all(timing[p, fpga] == np.iinfo("u8").max)
                            continue
                        assert (
                            timing[p, fpga, 0]
                            == first_count + frame * 64 + offsets[fpga]
                        )
                        ns = (
                            first_ns + frame * 64 * 1080
                            if packet_format == "codif"
                            else np.iinfo("u8").max
                        )
                        assert int(timing[p, fpga, 1]) == ns

        np.testing.assert_array_equal(f["raw_stream_index"], streams)
        np.testing.assert_array_equal(f["raw_fine_bin"], np.arange(3, 30))
        centres = 781250 * np.arange(110, 118)[:, None]
        np.testing.assert_allclose(
            f["frequency_hz"],
            (centres + np.arange(-13, 14) * (781250 / 27)).ravel(),
            rtol=0,
            atol=1e-6,
        )
        assert f["iq"].dtype == np.dtype("i1")
        assert f["iq"].id.get_create_plist().get_fill_time() == h5py.h5d.FILL_TIME_NEVER
        for name in ("scale", "fine_valid", "arrived", "packet_time", "first_sample"):
            assert (
                f[name].id.get_create_plist().get_fill_time()
                != h5py.h5d.FILL_TIME_NEVER
            )
        assert f["scale"].dtype == np.dtype("float32")
        assert f["iq"].shape == (2, 8, 512, len(streams), 27, 2)
        assert f["scale"].shape == (2, 8, 32, len(streams))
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
            if ch == 5:
                expected[510:527, 2] = False  # PFB history in the next block
            np.testing.assert_array_equal(valid, expected)
            quantized = f["iq"][:, ch].reshape(1024, len(streams), 27, 2)
            scales = f["scale"][:, ch].reshape(64, len(streams))
            for col, src in enumerate(streams):
                fpga, adc_index = divmod(src, 20)
                time = np.arange(32768)
                pos, frame = time % 64, time // 64
                real = (pos + adc_index + frame + 7 * ch + 11 * fpga) % 256 - 128
                imag = (5 * pos - 3 * adc_index + 9 * frame + ch - fpga) % 256 - 128
                if src == 0:
                    real = np.array([120, 0, -120, 0])[time % 4]
                    imag = np.array([0, 120, 0, -120])[time % 4]
                if src == 2:
                    real = imag = np.zeros_like(time)
                code = adc_index + frame + ch + fpga
                if packet_format == "codif":
                    gain = 2 ** np.minimum(code % 11, 8)
                else:
                    gain = code % 7 - 3
                    if adc_index == 19:
                        gain = np.where(frame % 2, -32768, 32767)
                raw = (real + 1j * imag) * (1 if adc_index == 0 else gain)
                groups = np.pad(raw, (480, 0)).reshape(-1, 32)
                filtered = sum(groups[i : i + 1024] * tap for i, tap in enumerate(taps))
                fine = np.fft.fftshift(np.fft.fft(filtered, axis=1), axes=1)[:, 3:30]
                fine[~valid[:, fpga]] = 0
                values = np.stack((fine.real, fine.imag), axis=-1)
                stored = quantized[:, col]
                assert np.all(stored[~valid[:, fpga]] == 0)
                if src == 0:
                    # Input rotates +1/4 turn per coarse sample: shifted FFT
                    # bin 24, or index 21 in the retained band.
                    power = np.sum(stored.astype(float) ** 2, axis=-1)
                    assert np.all(power[valid[:, fpga]].argmax(axis=-1) == 21)
                step = scales[:, col]
                assert np.isfinite(step).all() and np.all(step >= 0)
                assert not np.any(stored == -128)
                assert np.all(stored.reshape(64, 16, 27, 2)[step == 0] == 0)
                np.testing.assert_allclose(
                    step,
                    np.max(np.abs(values.reshape(64, 16, 27, 2)), axis=(1, 2, 3)) / 127,
                    rtol=1e-5,
                    atol=1e-5,
                )
                if src == 2:
                    assert (
                        not step.any()
                    ), "connected silent stream must have zero scale"
                step = np.repeat(step, 16)[:, None, None]
                codes = np.divide(
                    values, step, out=np.zeros_like(values), where=step > 0
                )
                nearest = np.rint(codes)
                # A float32 GPU FFT can land on either side of a float64
                # reference half-step. Check exact bytes everywhere else.
                unambiguous = np.abs(codes - nearest) < 0.498
                np.testing.assert_array_equal(stored[unambiguous], nearest[unambiguous])
                assert np.all(
                    np.abs(quantized[:, col] * step - values) <= 0.501 * step + 1e-3
                )


@pytest.fixture(scope="module")
def hdf5_fault_library(tmp_path_factory):
    directory = tmp_path_factory.mktemp("hdf5_fault")
    source = Path(__file__).parent / "support" / "voltage_write_fault.c"
    library = directory / "fault.so"
    cflags = subprocess.check_output(
        ["pkg-config", "--cflags", "hdf5"], text=True
    ).split()
    subprocess.run(
        ["cc", "-shared", "-fPIC", *cflags, str(source), "-ldl", "-o", str(library)],
        check=True,
    )
    return library


@pytest.mark.parametrize("recording", ["codif"], indirect=True)
@pytest.mark.parametrize("fault", ["pause", "overflow", "error", "metadata", "iq"])
def test_disk_write_preserves_committed_data(recording, fault, hdf5_fault_library):
    directory, args, _, _, first_count, first_ns, _ = recording
    args = args.copy()
    args[args.index("-v") + 1] = fault + ".h5"
    if fault == "overflow":
        args += ["--loop"]
        args[args.index("--obs-length") + 1] = "0"

    read_fd, write_fd = os.pipe()
    env = dict(
        os.environ,
        LD_PRELOAD=str(hdf5_fault_library),
        VOLTAGE_WRITE_FAULT=fault,
        VOLTAGE_RELEASE_FD=str(read_fd),
    )
    log = directory / (fault + ".log")
    try:
        with (
            log.open("w") as output,
            subprocess.Popen(
                args,
                cwd=directory,
                env=env,
                pass_fds=(read_fd,),
                stdout=output,
                stderr=subprocess.STDOUT,
            ) as proc,
        ):
            try:
                if fault == "overflow":
                    # Resume the write only once the recorder has actually
                    # stopped intake. Independent of replay and disk speed.
                    deadline = time.monotonic() + 90
                    while "Voltage writer queue full" not in log.read_text():
                        assert (
                            proc.poll() is None and time.monotonic() < deadline
                        ), log.read_text()
                        time.sleep(0.05)
                    os.write(write_fd, b"1")
                rc = proc.wait(timeout=120)
            finally:
                if proc.poll() is None:
                    proc.kill()
    finally:
        os.close(read_fd)
        os.close(write_fd)

    assert rc == (0 if fault == "pause" else 1), log.read_text()
    capacity = int(os.environ.get("STARSPIN_VOLTAGE_BUFFERS", "64")) - 2
    _, marker, summary = log.read_text().rpartition(
        f"Voltage writer: queue=0/{capacity} "
    )
    assert marker, log.read_text()
    stats = dict(field.split("=") for field in summary.splitlines()[0].split())
    assert float(stats["avg_output_ms"]) >= float(stats["avg_iq_ms"]) > 0
    assert float(stats["avg_channelize_ms"]) > 0
    with (
        h5py.File(directory / (fault + ".h5")) as out,
        h5py.File(directory / "out.h5") as ref,
    ):
        assert out.attrs["writer_capacity"] == capacity
        assert out.attrs["finished"] == (fault == "pause")
        assert out.attrs["writer_overflow"] == (fault == "overflow")
        blocks = int(out.attrs["blocks_written"])
        assert int(stats["blocks"]) == blocks
        if fault in ("error", "metadata", "iq"):
            assert blocks == 1 and out["iq"].shape[0] == 2
        elif fault == "overflow":
            # The first write was held until intake stopped. Every available
            # slot must have been filled and then committed in order.
            assert blocks == capacity
            assert int(stats["peak"]) == capacity
            if capacity > 2:
                # The blocked write and subsequent backlog exercise both slots.
                assert 0 < int(stats["overlap_blocks"]) < blocks
                # Block 2 reuses slot 0. The 520-packet replay restarts 16
                # fine ticks into that block. Skip one scale group for FIR
                # startup, then compare the repeated data with the reference.
                for name in ("iq", "fine_valid"):
                    np.testing.assert_array_equal(
                        out[name][2, :, 32:], ref[name][0, :, 16:496]
                    )
                np.testing.assert_array_equal(
                    out["scale"][2, :, 2:], ref["scale"][0, :, 1:31]
                )
        else:
            assert blocks == ref.attrs["blocks_written"]
        # Compare every committed block covered by the finite reference,
        # including quantized bytes, float scales, masks and original times.
        common = min(blocks, int(ref.attrs["blocks_written"]))
        for name in [
            "iq",
            "scale",
            "fine_valid",
            "arrived",
            "packet_time",
            "first_sample",
        ]:
            np.testing.assert_array_equal(out[name][:common], ref[name][:common])
        for b in range(blocks):
            arrived = out["arrived"][b].astype(bool)
            measured = out["packet_time"][b][arrived]
            offsets = ((b * 256 + np.arange(256, dtype="u8")) * 64)[None, :, None]
            offsets = np.broadcast_to(offsets, arrived.shape)[arrived]
            np.testing.assert_array_equal(measured[:, 0], first_count + offsets)
            np.testing.assert_array_equal(measured[:, 1], first_ns + 1080 * offsets)


@pytest.mark.parametrize("recording", ["codif"], indirect=True)
def test_direct_raw(recording):
    directory, original, *_ = recording
    args = original.copy()
    args[args.index("-v") + 1] = "direct.hdf5"
    subprocess.run(args + ["--direct-raw"], cwd=directory, check=True, timeout=120)
    raw = directory / "direct.raw"
    with (
        h5py.File(directory / "direct.hdf5") as meta,
        h5py.File(directory / "out.h5") as ref,
    ):
        attrs = meta.attrs
        assert attrs["format"] == "lambda-fine-raw-v1"
        assert attrs["finished"] == 1 and attrs["writer_overflow"] == 0
        assert attrs["output_huge_pages"] in (0, 1)
        assert "iq" not in meta
        stride = int(attrs["raw_block_bytes"])
        assert raw.stat().st_size == stride * int(attrs["blocks_written"]) == stride * 2
        offset = 0
        arrays = {}
        for name in (
            "packet_time",
            "arrived",
            "iq",
            "scale",
            "fine_valid",
            "first_sample",
        ):
            assert attrs["raw_offset_" + name] == offset
            ds = ref[name]
            count = int(np.prod(ds.shape[1:]))
            arrays[name] = np.stack(
                [
                    np.fromfile(
                        raw, dtype=ds.dtype, count=count, offset=block * stride + offset
                    ).reshape(ds.shape[1:])
                    for block in range(2)
                ]
            )
            offset += (count * ds.dtype.itemsize + 4095) // 4096 * 4096
        assert offset == stride
        # Independent unpaced replays can start a few packet frames apart.
        first = arrays["first_sample"]
        assert int(first[1]) - int(first[0]) == 256 * 64
        np.testing.assert_array_equal(arrays["packet_time"][:, 0, 0, 0, 0], first)
        assert np.all(arrays["arrived"][:, 0])
        assert np.all(arrays["fine_valid"][1, 0])
        assert np.any(arrays["iq"]) and np.all(np.isfinite(arrays["scale"]))
        compare_replays(arrays, ref)


def compare_replays(arrays, ref):
    # Different start packets move the 16-tick scale boundaries. Compare
    # dequantised I/Q to within the sum of the two half-step uncertainties.
    delta = int(ref["first_sample"][0]) - int(arrays["first_sample"][0])
    if not delta:
        for name, actual in arrays.items():
            np.testing.assert_array_equal(actual, ref[name][:])
        return
    assert delta % 64 == 0 and abs(delta) <= 8 * 64
    left, right = max(0, delta // 64), max(0, -delta // 64)
    packets = 512 - max(left, right)

    def series(source, name, ch):
        ds = source[name]
        return ds[:, ch].reshape(-1, *ds.shape[3:])

    def volts(source, start, ch):
        # Skip startup filter history in both streams.
        span = slice(2 * start + 15, 2 * (start + packets))
        scale = series(source, "scale", ch).repeat(16, axis=0)[span, :, None, None]
        return series(source, "iq", ch)[span] * scale, scale

    for ch in range(8):
        for name in ("packet_time", "arrived", "fine_valid"):
            factor = 2 if name == "fine_valid" else 1
            skip = 15 if factor == 2 else 0
            np.testing.assert_array_equal(
                series(arrays, name, ch)[
                    left * factor + skip : (left + packets) * factor
                ],
                series(ref, name, ch)[
                    right * factor + skip : (right + packets) * factor
                ],
            )
        x, dx = volts(arrays, left, ch)
        y, dy = volts(ref, right, ch)
        assert np.all(np.abs(x - y) <= 0.501 * (dx + dy) + 1e-3)
