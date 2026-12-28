"""Anatomical posture in rest space. Every registered layer follows the same continuous displacement."""
from __future__ import annotations

import numpy as np

from . import design
from .catmull import smoothstep as ease


def _bell(z, center, length):
    return np.exp(-((z - center) / length) ** 2)


def warp(points, params):
    p = np.array(points, dtype=float, order="C", copy=True)
    if not params.posture or not len(p):
        return p
    bones = {name: (a, b) for name, _, a, b in design.value("rig", "BASE")}
    hip = bones["thigh.L"][0][2]
    navel = design.value("body", "navel")["centre"]
    ribs, collar = (b[2] for b in bones["chest"])
    clavicle = .001 * np.asarray(design.value("shoulders_v8", "pivot"), float)
    elbow, wrist = np.asarray(bones["forearm.L"])
    x, y, z = np.asarray(points, float).T
    # Shoulder tilt must take the upper arm, the sleeve and the hand with it.
    # At waist height the arm field lies entirely outside the pelvis.
    ax = np.abs(x)
    fore = ease(elbow[2] + .06, wrist[2] - .01, z)
    root = ease(clavicle[0]*.26, clavicle[0]*1.04, ax)
    end = ease(.112 + .054*fore, .172 + .060*fore, ax)
    split = ease(clavicle[2] - .188, clavicle[2] + .025, z)
    arm = end + split * (root - end)
    arm *= ease(wrist[2] - .27, wrist[2] - .135, z) * ease(collar + .087, collar, z)
    arm *= ease(.19, .09, np.abs(y - elbow[1]))
    spine = 1. - arm

    # Move the waist landmark, not the entire rib cage or pelvis.
    line = ease(hip - .018, navel - .04, z) * ease(ribs + .116, navel, z)
    p[:, 2] += .038 * params.waist_height * spine * line
    slope = params.shoulder_slope
    crest = ease(clavicle[0] * .64, clavicle[0] * 1.23, ax) * _bell(z, clavicle[2] + .019, .071)
    p[:, 2] += ((.014 - .005 * slope) * slope - .0058 * max(slope, 0.)**2 * crest) * arm

    if params.pelvis_tilt:
        # Positive rotation pitches the front down and the rear up. Preserve
        # the front abdominal plane; the lumbar hollow lives behind the axis.
        tilt = params.pelvis_tilt
        rear = ease(-.042, .050, y)
        caudal = _bell(z, hip - .018, .127)
        lumbar = _bell(z, navel - .025, .103)
        depth = (y - bones["hips"][0][1])
        p[:, 1] += tilt * spine * ((.003 + .009*rear) * caudal - (.002 + .010*rear) * lumbar)
        p[:, 2] += tilt * spine * .110 * depth * caudal * ease(.24, .12, np.abs(depth))

    if params.chest_posture:
        extend = params.chest_posture
        sternum = _bell(z, ribs + .095, .102)
        scapula = _bell(z, collar - .058, .119)
        front = ease(.017, -.063, y)
        cervix = ease(collar - .044, collar + .085, z)
        # Lift the sternum, draw shoulders back and carry the cranium over the base of the neck.
        p[:, 1] += extend * (arm * .023 + spine * (cervix * .012 - sternum * front * .016
                              - .007 * scapula * (1. - front)))
        p[:, 2] += extend * (spine * sternum * (.003 + .012 * front) + .004 * arm)
    return p
