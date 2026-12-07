"""Dimensions in metres, shared by the authored bottle, bin and PhysX colliders."""
import numpy as np

SIDES = 48
BIN_PROFILE = [(0,-.22),(.084,-.22),(.105,-.008),(.104,0),(.097,0),(.077,-.205),(0,-.205)]
HANDLE_RADIUS = .0035
RATE = 480

def bottle_profiles(length):
    return {
        "Plastic":[(0,-length),(.030,-length),(.034,-length+.012),(.034,-.048),(.016,-.023),(.014,-.014)],
        "Label":[(.0344,-length+.026),(.0344,-.068)],
        "LabelStripe":[(.0347,-.083),(.0347,-.075)],
        "Cap":[(.015,-.018),(.015,.002),(0,.002)],
    }

def ring_points(profile, angles):
    return np.array([(r*np.cos(a),r*np.sin(a),z) for r,z in profile for a in angles])

def bottle_matrix(point,z):
    x=np.cross([0.,1.,0.],z)
    x/=np.linalg.norm(x)
    matrix=np.eye(4)
    matrix[:3,:3]=np.column_stack([x,np.cross(z,x),z])
    matrix[:3,3]=point
    return matrix
