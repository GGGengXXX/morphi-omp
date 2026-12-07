"""Independent intersection test on the rendered USD surfaces, including subframes."""
import argparse
import json
from pathlib import Path

import fcl
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation


def triangles(mesh):
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    assert np.all(counts==4)
    faces=np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,4)
    return np.vstack([faces[:,[0,1,2]],faces[:,[0,2,3]]])


def mesh_object(points,faces):
    model=fcl.BVHModel()
    model.beginModel(len(faces),len(points))
    model.addSubModel(np.ascontiguousarray(points,dtype=np.float64),np.ascontiguousarray(faces,dtype=np.int32))
    model.endModel()
    return fcl.CollisionObject(model)


def capsule(a,b,r):
    axis=b-a
    direction=axis/np.linalg.norm(axis)
    cross=np.cross([0.,0.,1.],direction)
    angle=np.arctan2(np.linalg.norm(cross),direction[2])
    rotation=Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-12)*angle).as_matrix()
    return fcl.CollisionObject(fcl.Capsule(r,np.linalg.norm(axis)),fcl.Transform(rotation,(a+b)/2))


def inspect(path,output):
    stage=Usd.Stage.Open(str(path))
    bucket=UsdGeom.Xformable(stage.GetPrimAtPath("/World/Bin"))
    picked=stage.GetPrimAtPath("/World/PickedBottle")
    xf=UsdGeom.Xformable(picked)
    bowl=UsdGeom.Mesh(stage.GetPrimAtPath("/World/Bin/Bowl"))
    pts=np.array(bowl.GetPointsAttr().Get())
    faces=triangles(bowl)
    # Classify the actual two horizontal bottom surfaces separately from rim and wall.
    pz=pts[faces,2]
    bottom=(np.ptp(pz,axis=1)<1e-6)&(np.mean(pz,axis=1)<-.2)
    wall_obj=mesh_object(pts,faces[~bottom])
    bottom_obj=mesh_object(pts,faces[bottom])
    curve=UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/BinHandle"))
    radius=float(curve.GetWidthsAttr().Get()[0])/2
    vertices=[]; facets=[]; offset=0
    for prim in picked.GetChildren():
        mesh=UsdGeom.Mesh(prim)
        if not mesh: continue
        local=np.array(mesh.GetPointsAttr().Get())
        vertices.append(local);facets.append(triangles(mesh)+offset)
        offset+=len(local)
    vertices=np.concatenate(vertices);facets=np.concatenate(facets)
    failures={name:[] for name in ("wall_or_rim","bottom","handle")}
    # Bounding box of the vessel (including separately animated handle) for broad-phase culling.
    n=round((stage.GetEndTimeCode()-stage.GetStartTimeCode())*480/stage.GetTimeCodesPerSecond())+1
    request=fcl.CollisionRequest()
    lowest_wall_z=float(pts[:,2].min())
    inner_floor=float(pz[bottom].max())
    for step in range(n):
        t=stage.GetStartTimeCode()+step*stage.GetTimeCodesPerSecond()/480
        m=np.array(xf.GetLocalTransformation(t)).T
        bin_pos=np.array(bucket.GetLocalTransformation(t).ExtractTranslation())
        v=vertices@m[:3,:3].T+m[:3,3]-bin_pos
        handle=np.array(curve.GetPointsAttr().Get(t))-bin_pos
        obj_box=np.vstack([pts,handle+radius,handle-radius])
        if np.any(v.min(axis=0)>obj_box.max(axis=0)) or np.any(v.max(axis=0)<obj_box.min(axis=0)):
            continue
        bottle=mesh_object(v,facets)
        def hits(obstacle):
            return bool(fcl.collide(bottle,obstacle,request,fcl.CollisionResult()))
        if hits(wall_obj): failures["wall_or_rim"].append(step)
        if hits(bottom_obj): failures["bottom"].append(step)
        if any(hits(capsule(a,b,radius)) for a,b in zip(handle,handle[1:])):
            failures["handle"].append(step)
    r=np.linalg.norm(v[:,:2],axis=1)
    # Inner wall tapers linearly; a regular 48-sided polygon lies inside the circular profile.
    bins=np.unique(np.round(pts[:,2],6))
    radii=[np.hypot(*a[:2]) for a in pts if np.isclose(a[2],0)]
    rim_inner=min(radii)
    floor_inner=max(np.linalg.norm(pts[np.isclose(pts[:,2],inner_floor),:2],axis=1))
    r_inner=floor_inner+(rim_inner-floor_inner)*np.clip((v[:,2]-inner_floor)/(-inner_floor),0,1)
    end_side=float(np.min(r_inner*np.cos(np.pi/48)-r))
    data={"sample_hz":480,"sample_count":n,"bottle_mesh_parts":len(picked.GetChildren()),
          "intersecting_samples":{k:len(a) for k,a in failures.items()},
          "first_intersection_source_frame":{k:(1020+a[0]/16 if a else None) for k,a in failures.items()},
          "final_lowest_point_from_inner_floor_mm":float((v[:,2].min()-inner_floor)*1000),
          "final_lowest_point_from_outside_bottom_mm":float((v[:,2].min()-lowest_wall_z)*1000),
          "final_conservative_side_clearance_mm":end_side*1000,
          "final_highest_point_from_rim_mm":float(v[:,2].max()*1000)}
    data["passed"]=not any(failures.values()) and data["final_lowest_point_from_inner_floor_mm"]>=0 and end_side>=0 and bool(v[:,2].max()<0)
    output.write_text(json.dumps(data,indent=2))
    print(json.dumps(data),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    inspect(args.stage,args.output)
