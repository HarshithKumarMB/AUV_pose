"""Load the field sonar run (sonar_read3) with the ROV attitude, on the GPS clock.

Clocks (checked on recording 2026-11-11-09-57.svlz):
- Sonar CSV: the high 32 bits of timestamp_ms are a ms counter; the low 32
  bits are constant.
- The .svlz header pairs the computer's os_uptime with a UTC timestamp.
- MAVLink messages in the .svlz carry the autopilot's time_boot_ms.
The first sonar ping and the first ATTITUDE message both sit at the start of
the recording (both logs also end 2.5 s apart), so each clock is tied to
os_uptime by its first sample:
    os_uptime = counter_s + (header_os_uptime - first_counter_s)     (~4.5 s)
    boot_s    = os_uptime + (first_boot_s - header_os_uptime)        (~-2.1 s)
GPS time (load_gps, t = 0 at the first NMEA fix, 09:57:11 UTC) follows from
the header's UTC timestamp.
"""

import gzip
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent.parent / "data"
SONAR_ZIP = DATA / "csv/raw_sonar/OneDrive_1_12-11-2026.zip"
SONAR_MEMBER = "sonar_read3.csv"
RECORDING = DATA / "sonar_recordings/2026-11-11-09-57.svlz"
GPS_START_UTC = datetime.fromisoformat("2026-11-11T09:57:11+00:00")

_MSG = re.compile(rb'"message": \{(.*?)\n  \}', re.S)
_KV = re.compile(rb'"(\w+)": ("[^"]*"|[-\d.eE]+)')


def read_recording():
    """Header dict and ROV attitude from the .svlz recording.

    att has columns boot_s, roll, pitch, yaw [rad] and depth [m, positive
    down, from GLOBAL_POSITION_INT relative_alt].
    """
    raw = gzip.open(RECORDING).read()
    header, _ = json.JSONDecoder().raw_decode(raw[raw.index(b"{"):].decode("latin-1"))

    att, pos = [], []
    for block in _MSG.findall(raw):
        kv = dict(_KV.findall(block))
        kind = kv.get(b"type", b"").strip(b'"')
        if kind == b"ATTITUDE":
            att.append([float(kv[k]) for k in (b"time_boot_ms", b"roll", b"pitch", b"yaw")])
        elif kind == b"GLOBAL_POSITION_INT":
            pos.append([float(kv[b"time_boot_ms"]), -float(kv[b"relative_alt"]) / 1000])
    att = pd.DataFrame(att, columns=["boot_ms", "roll", "pitch", "yaw"])
    pos = pd.DataFrame(pos, columns=["boot_ms", "depth"])
    att = att.drop_duplicates("boot_ms").sort_values("boot_ms")
    pos = pos.drop_duplicates("boot_ms").sort_values("boot_ms")
    att["boot_s"] = att.pop("boot_ms") / 1000
    att["depth"] = np.interp(att.boot_s, pos.boot_ms / 1000, pos.depth)
    att["yaw"] = np.unwrap(att.yaw)
    return header, att


def load_run():
    """Sonar returns, ROV attitude and sonar mount options for sonar_read3.

    Returns have t (GPS time axis) and boot_s (attitude clock) columns.
    """
    header, att = read_recording()
    with zipfile.ZipFile(SONAR_ZIP) as z, z.open(SONAR_MEMBER) as f:
        son = pd.read_csv(f, usecols=["ping_number", "timestamp_ms", "angle_deg",
                                      "range_m", "power"])
    counter_s = (son.pop("timestamp_ms").values >> 32) / 1000.0
    os_up = float(header["os_uptime"])
    os_s = counter_s + (os_up - counter_s.min())
    son["boot_s"] = os_s + (att.boot_s.iloc[0] - os_up)
    utc0 = datetime.fromisoformat(header["timestamp"].replace("Z", "+00:00"))
    son["t"] = os_s - os_up + (utc0 - GPS_START_UTC).total_seconds()
    return son, att, header["session_devices"][0]["options"]
