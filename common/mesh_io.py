"""Shared mesh attributes, triangle indices and surface queries in the caller’s units."""
from __future__ import annotations

import numpy as np


def vertex_field(mesh, field):
    data=np.empty(3*len(mesh.vertices),dtype=np.float32)
    mesh.vertices.foreach_get(field,data)
    return data


def positions(mesh,attr=None):
    if attr is None:
        return vertex_field(mesh,"co").reshape(-1,3).astype(float)
    data=np.empty((len(mesh.vertices),3),dtype=np.float32)
    mesh.attributes[attr].data.foreach_get("vector",data.ravel())
    return data.astype(float)


def triangles(mesh):
    mesh.calc_loop_triangles()
    faces=np.empty((len(mesh.loop_triangles),3),np.int32)
    mesh.loop_triangles.foreach_get("vertices",faces.ravel())
    return faces


def surface_tree(points, faces):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(points.tolist(),faces.tolist(),all_triangles=True)
