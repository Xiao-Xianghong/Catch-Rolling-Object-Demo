"""RoboClock Household B2 procedural props, at source revision a6f49de.

Upstream MIT license: ../assets/roboclock/LICENSE.
"""

import math

import numpy as np
from pxr import UsdGeom, UsdShade

OBJECTS = {  # name: lane offset, diameter, length, mass (kg)
    'cup': dict(s=-.12, d=.050, l=.086, m=.095),
    'egg': dict(s=-.04, d=.044, l=.058, m=.058),
    'pill_bottle': dict(s=.04, d=.041, l=.074, m=.060),
    'apple': dict(s=.12, d=.052, l=.052, m=.085),
}


def lathe(s, path, profile, mat, seg=48, arc=(0., 360.)):
    """Surface of revolution about local z. profile: (r, z) rows; r = 0 closes an end."""
    prof = np.asarray(profile, float)
    closed = arc[1]-arc[0] >= 360.
    n = seg if closed else seg+1
    a = np.radians(np.linspace(arc[0], arc[1], seg+1))[:n]
    pts = np.array([[r*math.cos(t), r*math.sin(t), z] for r, z in prof for t in a])
    tang = np.gradient(prof, axis=0)
    nr, nz = tang[:, 1], -tang[:, 0]
    nrm = np.array([[nr[i]*math.cos(t), nr[i]*math.sin(t), nz[i]] for i in range(len(prof)) for t in a])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    faces = []
    for i in range(len(prof)-1):
        for j in range(seg):
            k = (j+1) % n
            faces += [i*n+j, i*n+k, (i+1)*n+k, (i+1)*n+j]
    m = UsdGeom.Mesh.Define(s, path)
    m.CreatePointsAttr(pts.tolist())
    m.CreateNormalsAttr(nrm.tolist())
    m.SetNormalsInterpolation('vertex')
    m.CreateFaceVertexCountsAttr([4]*(len(faces)//4))
    m.CreateFaceVertexIndicesAttr(faces)
    m.CreateDoubleSidedAttr(True)
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateExtentAttr([pts.min(0).tolist(), pts.max(0).tolist()])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def ovoid(rmax, half, taper=0., n=33):
    """Egg profile along z: taper > 0 narrows the +z end."""
    t = np.linspace(0, math.pi, n)
    return np.c_[rmax*np.sin(t)*(1-taper*np.cos(t)), half*np.cos(t)]


def apple(rmax, n=41):
    t = np.linspace(.0, math.pi, n)
    rho = rmax*(1-.30*np.exp(-(t/.42)**2)-.22*np.exp(-((math.pi-t)/.38)**2))
    return np.c_[rho*np.sin(t), .95*rho*np.cos(t)]


def visuals(s, root, name, looks):
    o = OBJECTS[name]
    r, ln = o['d']/2, o['l']/2
    if name == 'egg':
        lathe(s, root+'/Shell', ovoid(r, ln, .10), looks['shell'])
        lathe(s, root+'/Stamp', ovoid(r+.0002, ln+.0002, .10, 33)[12:20], looks['stamp'], seg=12, arc=(-22., 22.))
    elif name == 'apple':
        lathe(s, root+'/Skin', apple(r), looks['apple'], seg=64)
        lathe(s, root+'/Blush', apple(r+.0002, 41)[8:30], looks['blush'], seg=20, arc=(-70., 70.))
        lathe(s, root+'/Stem', [[.0013, r*.62], [.0012, r*.80], [.0017, r*.96], [0., r*.97]], looks['stem'], seg=10)
    elif name == 'pill_bottle':
        body = ln*.62
        lathe(s, root+'/Body', [[0., -ln], [r*.94, -ln], [r, -ln+.002], [r, body], [r*.86, body+.002], [r*.86, body+.006]], looks['amber'], seg=64)
        lathe(s, root+'/Cap', [[r*1.0, body+.004], [r*1.0, ln-.002], [r*.94, ln], [0., ln]], looks['cap'], seg=64)
        lathe(s, root+'/Label', [[r+.0002, -ln*.72], [r+.0002, ln*.34]], looks['label'], seg=30, arc=(-115., 115.))
    else:  # open plastic tumbler
        lathe(s, root+'/Cup', [[0., -ln], [r*.90, -ln], [r, -ln+.004], [r, ln], [r*.95, ln], [r*.95, -ln+.006], [0., -ln+.006]], looks['cup'], seg=64)
        lathe(s, root+'/Band', [[r+.0002, -ln*.1], [r+.0002, ln*.4]], looks['band'], seg=24, arc=(-60., 60.))


def materials(s, material):
    looks = dict(shell=material(s, 'EggShell', [.86, .71, .55], .5), stamp=material(s, 'EggStamp', [.62, .10, .12], .6),
                 apple=material(s, 'AppleSkin', [.62, .05, .06], .34), blush=material(s, 'AppleBlush', [.80, .52, .14], .36),
                 stem=material(s, 'AppleStem', [.20, .12, .06], .7),
                 amber=material(s, 'BottleAmber', [.62, .27, .05], .25), cap=material(s, 'BottleCap', [.90, .90, .88], .4),
                 label=material(s, 'BottleLabel', [.93, .93, .90], .6),
                 cup=material(s, 'CupBlue', [.10, .34, .62], .3), band=material(s, 'CupBand', [.92, .78, .22], .4))
    return looks
