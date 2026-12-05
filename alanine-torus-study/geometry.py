"""Periodic geometry utilities. Angles are in radians."""
import numpy as np


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def dihedral(points, box=None):
    """Signed torsion of four points; box has lattice vectors as rows."""
    bonds = np.diff(np.asarray(points, dtype=float), axis=0)
    if box is not None:
        frac = bonds @ np.linalg.inv(box)
        bonds = (frac - np.round(frac)) @ box
    b0, b1, b2 = -bonds[0], bonds[1], bonds[2]
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))
