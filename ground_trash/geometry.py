import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
def transforms(x):
    x = np.asarray(x)
    m = np.broadcast_to(np.eye(4), x.shape[:-1] + (4, 4)).copy()
    m[..., :3, :3] = Rotation.from_quat(x[...,3:7].reshape(-1,4)).as_matrix().reshape(m[..., :3,:3].shape)
    m[..., :3, 3] = x[..., :3]
    return m

def load():
    data = np.load(ROOT/"measured.npz")
    pose = np.load(ROOT/"links.npz")
    body = transforms(pose["poses"])
    odom = transforms(data["odometry"][:,:7])
    # Express the planar vehicle trajectory in its first frame.
    delta = np.linalg.inv(odom[0]) @ odom
    yaw = np.arctan2(delta[:,1,0],delta[:,0,0])
    delta[:,:3,:3] = Rotation.from_euler("z",yaw).as_matrix()
    delta[:,2,3] = 0
    body = delta[:,None] @ body
    by_path = dict(zip(pose["links"],body.swapaxes(0,1)))
    meta = json.loads((ROOT/"source.json").read_text())
    head = meta["cameras"]["head"]
    cam = by_path["/World/Robot/root_joint/head01_link"] @ np.linalg.inv(head["T_camera_link"]["T_target_source"])
    K = np.array(head["intrinsics"]["new_k"])
    # Pixel centres after resizing the 1080-pixel source to 540.
    K[:2] *= .5
    K[:2,2] -= .25
    return data, by_path, cam, K

def project(world, camera, K):
    point = np.linalg.inv(camera) @ np.r_[world, 1]
    h = K @ point[:3]
    return h[:2] / h[2]

def floor_point(uv, camera, K, z):
    ray = camera[:3,:3] @ np.linalg.solve(K,np.r_[uv,1])
    return camera[:3,3] + ray * ((z-camera[2,3])/ray[2])
