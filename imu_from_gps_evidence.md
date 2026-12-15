# Field IMU accelerations are derived from the GPS

**Finding:** the accelerations in `field_imu(in).csv` (`ax`, `ay`, `az`) are not
independent accelerometer measurements. Integrated, they reproduce the
*rounded* GPS output in `gps_ned(in).csv` to about 0.2–0.3 mm. A real
accelerometer cannot do that.

Reproduce:

```sh
python check_imu_from_gps.py
```

That prints the numbers below and writes `imgs/imu_vs_gps_displacement_change.png`.

![IMU vs GPS displacement change](imgs/imu_vs_gps_displacement_change.png)

## Evidence

### 1. The GPS log is rounded
- North positions are whole multiples of 0.1853 m, which is 1e-4 arcmin of
  latitude (the NMEA GGA resolution). The largest deviation from a whole
  multiple is 0.027 quanta.
- East positions are whole multiples of 0.1044 m, the same 1e-4 arcmin of
  longitude at the site (55.86° N).
- Height changes in steps of 0.1 m, also the GGA resolution.
- Source: the GGA messages in `../data/csv/field.csv` (the GPS's NMEA log)
  store latitude and longitude as `ddmm.mmmm` (e.g. `5551.4341,N`) and
  altitude to 0.1 m. `gps_ned(in).csv` is those fixes converted to metres from
  the first fix (checked: 286 fixes each, agreeing to 5 mm north, 0 mm down and
  8 cm east; the east difference fits a different Earth model).

### 2. The IMU predicts the GPS displacement change exactly
Over each 2 s window, the GPS displacement change `p[k+1] − 2p[k] + p[k−1]`
(how much the 1 s displacement changes from one second to the next)
equals the triangle-weighted integral of the acceleration. We used
`ax` = north, `ay` = east and `az − g` = down, after removing the mean of the
stationary first 2 s.

| | North | East | Down |
|---|---|---|---|
| GPS displacement-change RMS | 0.137 m | 0.112 m | 0.085 m |
| IMU prediction RMS | 0.137 m | 0.112 m | 0.085 m |
| Mismatch RMS | 0.30 mm | 0.19 mm | 0.22 mm |
| Correlation | 1.0000 | 1.0000 | 1.0000 |

The GPS displacement changes take only the discrete values 0, ±q and ±2q, where
q is the rounding step. The IMU prediction lands on each of those values (see
the right-hand panels of the figure).

### 3. A real IMU would be off by at least 7–13 cm
Suppose a perfect accelerometer measured the true motion. Its prediction would
still miss the GPS rounding error, which is uniform with std q/√12. The
displacement change of that error has std q/√2:

| | North | East | Down |
|---|---|---|---|
| Lower bound on the mismatch from rounding alone | 131 mm | 74 mm | 71 mm |
| Observed mismatch / bound | 0.002 | 0.003 | 0.003 |

This bound ignores the GPS's own noise. The GPS (CD-PA1616S) is specified at
3 m CEP50, so the real bound is larger. The observed mismatch is about 400
times below the bound. The accelerations therefore carry information about
when the GPS output ticks to its next rounded value, which is only
possible if they were computed from the rounded GPS track, for example as a
second derivative.

### 4. The IMU goes quiet exactly when the GPS does
About 26–30 windows per axis have a GPS displacement change of exactly 0. In
those windows the IMU prediction is 0.2–0.3 mm RMS.

### 5. The at-rest noise is far below the datasheet
In the first 2 s, while the vehicle is still, the noise std is 0.0045, 0.0021
and 0.0022 m/s² on `ax`, `ay` and `az`. The MPU-6000 datasheet (400 µg/√Hz)
gives 0.028 m/s² per sample at 100 Hz, so the data is 6–13 times quieter than
the chip can be.

### 6. Other supporting observations from the 2026-12-10 session
- The acceleration histograms are stepped and flat-shouldered, which is what
  differentiating a piecewise, rounded track produces (`plot_imu_hist.py`).
- Both horizontal axes carry the same constant +0.010 m/s² offset, which looks
  like a value added on afterwards.
- The heading search in the old smoother found 358° with a "y right" axis
  convention, and integrated `gz` came to only about 2°. That means `ax`/`ay`
  are already in the GPS north/east frame.

## Correction to the earlier analysis
The 2026-12-10 session said `az` did not follow the GPS height. That was wrong.
`az − g` matches the GPS **down** displacement change just as closely as the
horizontal axes match theirs (0.22 mm). The session's test treated `az` as
*up*, which flips the sign and gives a mismatch of 0.17 m.

`build_dr_gt.py` had the same flipped sign (`g − imu.az` used as down); it now
uses `imu.az − g`. The `FLAT` constraint had hidden it, since depth is held at 0.

The earlier horizontal mismatch of about 4 mm came from rotating `ax`/`ay` by
the fitted 358° heading. With no rotation, the mismatch is 0.2–0.3 mm.

## Consequences
- **GPS+IMU:** the smoother uses the GPS twice, once directly and once through
  the accelerations. Its millimetre-level fit to the GPS is circular and does
  not validate the smoother.
- **IMU-only dead reckoning:** the roughly 9.9 m of drift reflects a small bias
  on differentiated GPS. It says nothing about how a real Pixhawk IMU would
  drift.
- **What to do:** get the raw IMU (for ArduSub, the IMU messages in the
  onboard `.bin` log), or treat this dataset as simulated from the GPS and add
  realistic sensor noise and bias.
- **Gyro:** the gyro channels were not tested against the GPS here.
