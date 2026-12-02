"""Vectorized geometry. Units: metres, seconds, radians."""
import numpy as np


def segment_rect(a, b, rect, inflate=0.0):
    """Liang-Barsky slab intersection; supports broadcast endpoints."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    lo = np.asarray(rect[:2]) - inflate
    hi = np.asarray(rect[2:]) + inflate
    parallel = np.abs(d) < 1e-12
    outside = np.any(parallel & ((a < lo) | (a > hi)), axis=-1)
    safe_d = np.where(parallel, 1., d)
    u, v = (lo-a)/safe_d, (hi-a)/safe_d
    tlo = np.max(np.where(parallel, -np.inf, np.minimum(u,v)),axis=-1)
    thi = np.min(np.where(parallel, np.inf, np.maximum(u,v)),axis=-1)
    return (~outside) & (np.maximum(tlo,0.) <= np.minimum(thi,1.))


def visible(origin, points, rects, distance=9., fov=240., heading=0.):
    points = np.asarray(points, float)
    delta = points - np.asarray(origin)
    angles = (np.arctan2(delta[...,1],delta[...,0])-heading+np.pi)%(2*np.pi)-np.pi
    result = (np.linalg.norm(delta,axis=-1) <= distance) & (np.abs(angles)<=np.deg2rad(fov/2))
    for rect in rects:
        result &= ~segment_rect(origin,points,rect)
    return result


def visibility_reason(origin, point, rects, distance, fov):
    d = np.asarray(point)-np.asarray(origin)
    if np.linalg.norm(d)>distance: return 'out_of_range'
    if abs(np.arctan2(d[1],d[0])) > np.deg2rad(fov/2): return 'out_of_fov'
    if any(segment_rect(origin,point,r) for r in rects): return 'geometric_occlusion'
    return 'visible'


def swept_clearance(r0,r1,p0,p1,radius_sum):
    """Exact minimum relative distance for linear swept disks over one substep."""
    q=np.asarray(p0)-np.asarray(r0)
    v=(np.asarray(p1)-np.asarray(p0))-(np.asarray(r1)-np.asarray(r0))
    u=np.clip(-np.dot(q,v)/max(np.dot(v,v),1e-16),0,1)
    return float(np.linalg.norm(q+u*v)-radius_sum)


def point_rect_clearance(p,rect,radius):
    p=np.asarray(p); lo=np.array(rect[:2]); hi=np.array(rect[2:])
    outside=np.maximum(np.maximum(lo-p,p-hi),0)
    if np.any(outside):return float(np.linalg.norm(outside)-radius)
    return -float(min(*(p-lo),*(hi-p))+radius)
