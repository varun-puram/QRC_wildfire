"""Shared geographic helpers: an approximate California boundary polygon and
the three study regions used in the paper (North, Central, South).

The polygon is hand-digitised (about 0.05 deg accuracy) from the state's legal
boundary: the 42N Oregon line, the 120W Nevada line to Lake Tahoe, the oblique
Nevada line to the Colorado River, the river itself, the Mexican border and the
Pacific coastline. It is used only to clip satellite detections and stations
that fall inside the rectangular download box but outside the state.
"""
import numpy as np
from matplotlib.path import Path

CA_POLY = np.array([
    (-124.21, 42.00), (-120.00, 42.00), (-120.00, 39.00), (-114.63, 35.00),
    (-114.57, 34.80), (-114.43, 34.30), (-114.13, 34.27), (-114.43, 34.08),
    (-114.53, 33.93), (-114.50, 33.03), (-114.72, 32.72), (-117.12, 32.53),
    (-117.25, 32.85), (-117.38, 33.20), (-117.60, 33.40), (-118.10, 33.75),
    (-118.40, 33.75), (-118.50, 34.03), (-118.80, 34.02), (-119.20, 34.15),
    (-119.60, 34.42), (-120.00, 34.46), (-120.47, 34.45), (-120.64, 34.90),
    (-120.62, 35.20), (-120.90, 35.45), (-121.30, 35.80), (-121.90, 36.30),
    (-121.95, 36.60), (-121.80, 36.80), (-122.00, 36.97), (-122.40, 37.20),
    (-122.50, 37.50), (-122.52, 37.78), (-122.80, 38.00), (-123.00, 38.30),
    (-123.70, 38.95), (-123.80, 39.60), (-123.90, 40.00), (-124.40, 40.44),
    (-124.10, 40.90), (-124.15, 41.50), (-124.21, 42.00),
])
_CA_PATH = Path(CA_POLY)

REGIONS = ["North", "Central", "South"]
LAT_NORTH = 38.5   # North: lat >= 38.5
LAT_SOUTH = 35.5   # South: lat < 35.5 ; Central in between


def in_california(lon, lat, buffer_deg=0.03):
    """True for points inside the polygon grown by `buffer_deg`.
    The vertex list is ordered clockwise, for which matplotlib grows the
    path with a negative radius."""
    pts = np.column_stack([np.asarray(lon, float), np.asarray(lat, float)])
    return _CA_PATH.contains_points(pts, radius=-buffer_deg)


def region_of(lat):
    lat = np.asarray(lat, float)
    out = np.where(lat >= LAT_NORTH, "North", np.where(lat < LAT_SOUTH, "South", "Central"))
    return out
