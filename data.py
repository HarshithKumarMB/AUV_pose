"""Loaders for the field IMU and GPS (NED) datasets."""

from datetime import datetime
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent
IMU_PATH = DATA_DIR / "field_imu(in).csv"
GPS_PATH = DATA_DIR / "gps_ned(in).csv"

# The GPS file has no time column; it spans the same ~285 s as the IMU log.
GPS_RATE_HZ = 1.0
# UTC of the first fix (t = 0), from the NMEA log data/csv/field.csv.
GPS_START_UTC = datetime.fromisoformat("2026-11-11T09:57:11+00:00")


def load_imu(path=IMU_PATH):
    """IMU log at 100 Hz.

    Columns: time [s], ax, ay, az [m/s^2, gravity included, az ~ +9.81 at rest],
    gx, gy, gz [rad/s]. The file stores the gyro in mrad/s; it is converted here.
    """
    imu = pd.read_csv(path)
    imu[["gx", "gy", "gz"]] /= 1000.0
    return imu


def load_gps(path=GPS_PATH, rate_hz=GPS_RATE_HZ):
    """GPS positions in a local NED frame [m], one row per sample.

    The file has no header and no timestamps, so time is reconstructed as
    row_index / rate_hz.
    """
    gps = pd.read_csv(path, header=None, names=["north", "east", "down"])
    gps.insert(0, "time", gps.index / rate_hz)
    return gps


if __name__ == "__main__":
    imu = load_imu()
    gps = load_gps()
    print(f"IMU: {len(imu)} rows, t = {imu.time.iloc[0]}..{imu.time.iloc[-1]} s")
    print(imu.head(), "\n")
    print(f"GPS: {len(gps)} rows, t = {gps.time.iloc[0]}..{gps.time.iloc[-1]} s")
    print(gps.head())
