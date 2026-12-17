"""Sun position (NOAA solar calculator equations) and sun direction in a tile's frame."""
from __future__ import annotations
import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

# DALES (and so this dataset) was captured in Surrey, British Columbia, Canada.
SURREY = dict(lat=49.19, lon=-122.85, tz="America/Vancouver")


def solar_position(when: datetime, lat: float, lon: float) -> tuple[float, float]:
    """Return (azimuth_deg clockwise from north, elevation_deg) of the sun.

    `when` must be timezone-aware. Accurate to well under 1 degree, which is
    plenty for 0.5 m shadows.
    """
    t = when.astimezone(timezone.utc)
    # Julian day
    jd = (t - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)).total_seconds() / 86400.0 + 2451545.0
    jc = (jd - 2451545.0) / 36525.0
    gml = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360           # geom mean long sun
    gma = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)                     # geom mean anom sun
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    m = math.radians(gma)
    ctr = (math.sin(m) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
           + math.sin(2 * m) * (0.019993 - 0.000101 * jc) + math.sin(3 * m) * 0.000289)
    true_long = gml + ctr
    app_long = true_long - 0.00569 - 0.00478 * math.sin(math.radians(125.04 - 1934.136 * jc))
    mean_obliq = 23 + (26 + ((21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813)))) / 60) / 60
    obliq = mean_obliq + 0.00256 * math.cos(math.radians(125.04 - 1934.136 * jc))
    decl = math.degrees(math.asin(math.sin(math.radians(obliq)) * math.sin(math.radians(app_long))))
    y = math.tan(math.radians(obliq / 2)) ** 2
    l0 = math.radians(gml)
    eot = 4 * math.degrees(y * math.sin(2 * l0) - 2 * ecc * math.sin(m)
                           + 4 * ecc * y * math.sin(m) * math.cos(2 * l0)
                           - 0.5 * y * y * math.sin(4 * l0) - 1.25 * ecc * ecc * math.sin(2 * m))
    minutes = t.hour * 60 + t.minute + t.second / 60
    tst = (minutes + eot + 4 * lon) % 1440                                    # true solar time
    ha = tst / 4 - 180 if tst / 4 >= 0 else tst / 4 + 180                     # hour angle
    latr, decr, har = map(math.radians, (lat, decl, ha))
    cos_zen = math.sin(latr) * math.sin(decr) + math.cos(latr) * math.cos(decr) * math.cos(har)
    zen = math.degrees(math.acos(max(-1.0, min(1.0, cos_zen))))
    elev = 90 - zen
    az_num = math.sin(latr) * math.cos(math.radians(zen)) - math.sin(decr)
    az_den = math.cos(latr) * math.sin(math.radians(zen))
    az = math.degrees(math.acos(max(-1.0, min(1.0, az_num / az_den)))) if az_den else 0.0
    az = (az + 180) % 360 if ha > 0 else (540 - az) % 360
    return az, elev


def local_time(date: str, clock: str, tz: str = SURREY["tz"]) -> datetime:
    """local_time('2026-07-15', '15:30') -> aware datetime in the site's zone."""
    return datetime.fromisoformat(f"{date}T{clock}").replace(tzinfo=ZoneInfo(tz))


def sun_vector_in_tile(az_deg: float, elev_deg: float, north_xy) -> np.ndarray:
    """Unit vector pointing TOWARD the sun, in tile (x, y, z) coordinates.

    north_xy: the tile's north direction from north.csv. East is north turned
    90 degrees clockwise when viewed from above: (n_y, -n_x).
    """
    n = np.asarray(north_xy, dtype=float)
    n = n / np.linalg.norm(n)
    e = np.array([n[1], -n[0]])
    a, h = math.radians(az_deg), math.radians(elev_deg)
    horiz = math.cos(h) * (math.cos(a) * n + math.sin(a) * e)
    return np.array([horiz[0], horiz[1], math.sin(h)])
