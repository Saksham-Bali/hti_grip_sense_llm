"""Movesense ECG -> LSL bridge (lab-day device integration, like gazepoint_lsl.py).

    python movesense_lsl.py                          # use the sensor set in sensors.yaml, or the only one in range
    python movesense_lsl.py --scan                   # list Movesense sensors in range and exit
    python movesense_lsl.py --serial 212130001644 [--rate 250]

Connects to a Movesense chest-strap sensor (HR+, HR2, MD, Flash; firmware 2.3 or newer) over Bluetooth LE with the
Movesense GATT SensorData Protocol (GSP) and publishes one LSL stream, name "Movesense-ECG", type "ECG", which the
testbed picks up like the mock ECG stream (config/sensors.yaml needs no channel changes: mode raw, ecg_channel 0).

Channels:
  ECG            single-lead ECG in raw sensor counts (beat detection only uses the waveform's shape)
  sensor_ts_ms   the sensor's own timestamp of the packet's first sample (ms since sensor power-on), to check gaps

Timestamps: sensor time mapped onto the LSL clock with the smallest delay seen over the last 60 s, so samples keep
the sensor's own 250 Hz spacing. The script keeps scanning until the sensor shows up and reconnects if the link
drops. Serial: --serial, else streams.ecg.movesense_serial in sensors.yaml, else the only Movesense in range.
Before running: sensor NOT paired in Windows Bluetooth settings and not connected to a phone app. Ctrl+C stops it.
"""
from __future__ import annotations

import argparse
import asyncio
import struct
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:  # Windows consoles/log files are not UTF-8 by default
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import pylsl  # noqa: E402

try:
    from bleak import BleakClient, BleakScanner  # noqa: E402
except ImportError:
    print("[movesense] bleak is missing. Run:  powershell -ExecutionPolicy Bypass -File scripts\\setup.ps1 -Conda",
          flush=True)
    sys.exit(1)

GSP_SERVICE = "34802252-7185-4d5d-b431-630e7050e8f0"
WRITE_CHAR = "34800001-7185-4d5d-b431-630e7050e8f0"
NOTIFY_CHAR = "34800002-7185-4d5d-b431-630e7050e8f0"
CMD_HELLO, CMD_SUBSCRIBE, CMD_UNSUBSCRIBE = 0, 1, 2
RESP, DATA, DATA_PART2 = 0x01, 0x02, 0x03
REF_HELLO, REF_ECG = 1, 99
VALID_RATES = (125, 128, 200, 250, 256, 500, 512)
LABELS = ["ECG", "sensor_ts_ms"]
STREAM_NAME = "Movesense-ECG"
OFFSET_WINDOW_S = 60.0
FIRMWARE_TOO_OLD = 2


def log(msg: str) -> None:
    print(f"[movesense] {msg}", flush=True)


def parse_ecg(buf: bytes) -> tuple[int, tuple[int, ...]] | None:
    """(sensor timestamp ms, int32 samples) from the payload of one ECG DATA packet (+ DATA_PART2 bytes)."""
    if len(buf) < 4:
        return None
    ts = struct.unpack_from("<I", buf, 0)[0]
    n = (len(buf) - 4) // 4
    return ts, (struct.unpack_from(f"<{n}i", buf, 4) if n else ())


class Clock:
    """Maps sensor time (s) to the LSL clock: offset = smallest (arrival - sensor time) over the last 60 s."""

    def __init__(self) -> None:
        self.hist: deque[tuple[float, float]] = deque()

    def reset(self) -> None:
        self.hist.clear()

    def offset(self, arrival: float, sensor_last_s: float) -> float:
        self.hist.append((arrival, arrival - sensor_last_s))
        while self.hist and arrival - self.hist[0][0] > OFFSET_WINDOW_S:
            self.hist.popleft()
        return min(d for _, d in self.hist)


class Bridge:
    def __init__(self, outlet: pylsl.StreamOutlet, rate: int) -> None:
        self.outlet, self.rate = outlet, rate
        self.clock = Clock()
        self.pending: list | None = None  # [arrival, bytearray]
        self.n = 0

    def on_data(self, arrival: float, payload: bytes) -> None:
        self.flush()
        self.pending = [arrival, bytearray(payload)]

    def on_part2(self, payload: bytes) -> None:
        if self.pending is not None:
            self.pending[1].extend(payload)

    def flush(self) -> None:
        if self.pending is None:
            return
        arrival, buf = self.pending
        self.pending = None
        parsed = parse_ecg(bytes(buf))
        if parsed is None or not parsed[1]:
            return
        ts_ms, samples = parsed
        t0 = ts_ms / 1000.0  # the sensor's timestamp is that of the packet's first sample
        off = self.clock.offset(arrival, t0 + (len(samples) - 1) / self.rate)
        for i, s in enumerate(samples):
            self.outlet.push_sample([float(s), float(ts_ms)], t0 + i / self.rate + off)
        self.n += len(samples)


def make_outlet(rate: int, serial: str) -> pylsl.StreamOutlet:
    info = pylsl.StreamInfo(STREAM_NAME, "ECG", len(LABELS), rate, pylsl.cf_double64, f"movesense-{serial or 'ecg'}")
    d = info.desc()
    d.append_child_value("source", "device")
    d.append_child_value("manufacturer", "Movesense (Suunto)")
    d.append_child_value("serial", serial)
    chans = d.append_child("channels")
    for lab, unit in zip(LABELS, ("counts", "ms")):
        ch = chans.append_child("channel")
        ch.append_child_value("label", lab)
        ch.append_child_value("unit", unit)
    return pylsl.StreamOutlet(info, chunk_size=0, max_buffered=360)


async def scan(timeout: float = 8.0) -> list[tuple[object, str, int]]:
    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    out = []
    for dev, adv in found.values():
        name = dev.name or adv.local_name or ""
        if "movesense" in name.lower():
            out.append((dev, name, adv.rssi))
    return out


async def find_sensor(serial: str):
    """Scan until the sensor is in range."""
    while True:
        sensors = await scan()
        if serial:
            match = [s for s in sensors if serial in s[1]]
            if match:
                return match[0][0], match[0][1]
            others = ", ".join(s[1] for s in sensors) or "none"
            log(f"sensor {serial} not in range (seen: {others}); wake it by wearing the strap with wet electrodes. "
                "Retrying...")
        elif len(sensors) == 1:
            return sensors[0][0], sensors[0][1]
        elif len(sensors) > 1:
            log("several Movesense sensors in range: " + ", ".join(s[1] for s in sensors)
                + ". Set streams.ecg.movesense_serial in config/sensors.yaml or pass --serial. Retrying...")
        else:
            log("no Movesense sensor in range; wear the strap with wet electrodes (or touch the two studs), close any "
                "phone app connected to it, remove it from Windows Bluetooth settings if paired. Retrying...")
        await asyncio.sleep(2.0)


async def stream(device, rate: int, bridge: Bridge) -> str:
    """One connection. Returns 'disconnected' or 'fatal'."""
    loop = asyncio.get_running_loop()
    hello_evt, sub_evt, gone = asyncio.Event(), asyncio.Event(), asyncio.Event()
    status: dict[str, int | None] = {}

    def on_disconnect(_client) -> None:
        loop.call_soon_threadsafe(gone.set)

    def handler(_char, data: bytearray) -> None:
        arrival = pylsl.local_clock()
        if len(data) < 2:
            return
        code, ref = data[0], data[1]
        if code == RESP:
            st = struct.unpack_from("<H", data, 2)[0] if len(data) >= 4 else None
            if ref == REF_HELLO:
                body = bytes(data[4:])
                if len(body) > 1:
                    parts = [p.decode("utf-8", "replace") for p in body[1:].split(b"\x00") if p]
                    info = ", ".join(f"{k}={v}" for k, v in zip(("serial", "product", "dfu_mac", "app", "version"), parts))
                    log(f"sensor info: {info}")
                hello_evt.set()
            elif ref == REF_ECG:
                status["ecg"] = st
                sub_evt.set()
        elif ref == REF_ECG and code == DATA:
            bridge.on_data(arrival, data[2:])
        elif ref == REF_ECG and code == DATA_PART2:
            bridge.on_part2(data[2:])

    async with BleakClient(device, disconnected_callback=on_disconnect, timeout=20.0) as client:
        if client.services.get_service(GSP_SERVICE) is None:
            log("this sensor's firmware is too old (no GATT SensorData service). Update it once with the Movesense "
                "Showcase phone app (DFU, firmware 2.3 or newer), then start again.")
            return "fatal"
        mtu = getattr(client, "mtu_size", None)
        log(f"connected, MTU {mtu}")
        if mtu and mtu < 185 and rate >= 250:
            log("MTU below 185: 250 Hz may lose packets; if the measured rate stays low, use --rate 125")
        bridge.clock.reset()
        await client.start_notify(NOTIFY_CHAR, handler)
        await client.write_gatt_char(WRITE_CHAR, bytes([CMD_HELLO, REF_HELLO]), response=True)
        try:
            await asyncio.wait_for(hello_evt.wait(), 3)
        except asyncio.TimeoutError:
            pass
        path = f"/Meas/ECG/{rate}"
        await client.write_gatt_char(WRITE_CHAR, bytes([CMD_SUBSCRIBE, REF_ECG]) + path.encode(), response=True)
        try:
            await asyncio.wait_for(sub_evt.wait(), 5)
        except asyncio.TimeoutError:
            log("no reply to the ECG subscription; waiting for data anyway")
        st = status.get("ecg")
        if st is not None and st >= 300:
            log(f"the sensor refused {path} (status {st}); try another --rate")
            return "fatal"
        log(f"streaming {path} -> LSL '{STREAM_NAME}'")

        last_n, last_t = bridge.n, time.monotonic()
        try:
            while not gone.is_set():
                try:
                    await asyncio.wait_for(gone.wait(), 10.0)
                except asyncio.TimeoutError:
                    pass
                now = time.monotonic()
                got = bridge.n - last_n
                hz = got / (now - last_t) if now > last_t else 0.0
                last_n, last_t = bridge.n, now
                note = ""
                if got == 0:
                    note = "  <- NO DATA: check the strap contact (wet electrodes), distance and battery"
                elif hz < 0.9 * rate:
                    note = "  <- LOW: check contact/distance; if it stays low use --rate 125"
                log(f"{bridge.n} samples sent; last 10 s: {hz:.1f} Hz{note}")
        finally:
            bridge.flush()
            if client.is_connected:
                try:
                    await client.write_gatt_char(WRITE_CHAR, bytes([CMD_UNSUBSCRIBE, REF_ECG]), response=True)
                    await client.stop_notify(NOTIFY_CHAR)
                except Exception:
                    pass
    return "disconnected"


def default_serial() -> str:
    try:
        from config import sensors_config
        ecg = ((sensors_config().get("streams") or {}).get("ecg") or {})
        return str(ecg.get("movesense_serial") or "").strip()
    except Exception:
        return ""


async def run(args) -> int:
    if args.scan:
        sensors = await scan(10.0)
        if not sensors:
            log("no Movesense sensors found")
        for _, name, rssi in sensors:
            print(f"{name}   (signal {rssi} dBm)", flush=True)
        return 0
    serial = args.serial or default_serial()
    device, name = await find_sensor(serial)
    log(f"found {name}")
    outlet = make_outlet(args.rate, serial or name.split()[-1])
    log(f"LSL stream '{STREAM_NAME}' is up ({len(LABELS)} channels, {args.rate} Hz)")
    bridge = Bridge(outlet, args.rate)
    while True:
        try:
            result = await stream(device, args.rate, bridge)
        except Exception as e:  # BLE connection errors are common; retry
            log(f"connection error: {type(e).__name__}: {e}")
            result = "disconnected"
        if result == "fatal":
            return FIRMWARE_TOO_OLD
        log("connection lost; reconnecting")
        await asyncio.sleep(2.0)
        device, _ = await find_sensor(serial or name.split()[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", action="store_true", help="list Movesense sensors in range and exit")
    ap.add_argument("--serial", default="", help="sensor serial (printed on the back); default from sensors.yaml")
    ap.add_argument("--rate", type=int, default=250, choices=VALID_RATES, help="ECG sample rate in Hz")
    args = ap.parse_args()
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        log("stopped")
        return 0


if __name__ == "__main__":
    sys.exit(main())
