"""Check displayed distal right arm and held object against the opposite arm, body and bin."""
from pathlib import Path
import argparse,json,re,sys
import numpy as np
import fcl
from pxr import Usd,UsdGeom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ground_trash'))
from check_contacts import capsule,mesh_object

parser=argparse.ArgumentParser();parser.add_argument('case',type=Path);args=parser.parse_args()
case=args.case;s=Usd.Stage.Open(str(case/'planned-pick.usda'))
right=[];body=[];vessel=[];bottle=[]
cache=UsdGeom.XformCache(0)
for p in Usd.PrimRange.Stage(s,Usd.TraverseInstanceProxies()):
    path=str(p.GetPath())
    if not p.IsA(UsdGeom.Mesh): continue
    if path.startswith('/World/PickedBottle/'): group=bottle
    elif path=='/World/Bin/Bowl': group=vessel
    elif path.endswith('/Visual') and '/Native_right/' in path: group=right
    elif path.endswith('/Visual') and '/Native_left/' in path: group=body
    elif '/visuals/' in path and re.search(r'/(Rarm[4-7]_Link|Rgripper_Link)/',path): group=right
    elif '/visuals/' in path and re.search(r'/(base_link|waist\w+_link|Larm\d+_Link|Lgripper_Link)/',path): group=body
    else: continue
    m=UsdGeom.Mesh(p); vs=np.asarray(m.GetPointsAttr().Get(),float); ids=np.asarray(m.GetFaceVertexIndicesAttr().Get()); counts=np.asarray(m.GetFaceVertexCountsAttr().Get())
    if np.all(counts==3):tri=ids.reshape(-1,3)
    elif np.all(counts==4):
        faces=ids.reshape(-1,4);tri=np.vstack([faces[:,[0,1,2]],faces[:,[0,2,3]]])
    else: raise ValueError(path)
    M=np.asarray(cache.GetLocalToWorldTransform(p)).T
    scale=np.linalg.norm(M[:3,:3],axis=0)
    vs=vs*scale
    # Bounding volume in the local mesh frame for cheap rejection.
    low=vs.min(0);high=vs.max(0)
    group.append((p,mesh_object(vs,tri),scale,(low+high)/2,(high-low)/2))
def place(group,c):
    items=[]
    for p,obj,scale,mid,half in group:
        M=np.array(c.GetLocalToWorldTransform(p)).T;r=M[:3,:3]/scale
        obj.setTransform(fcl.Transform(np.ascontiguousarray(r),M[:3,3].copy()))
        mx=r@mid+M[:3,3];hw=np.abs(r)@half
        items.append((str(p.GetPath()),obj,mx-hw,mx+hw))
    return items
hits={};request=fcl.CollisionRequest()
def check(src,dst,i):
    for a,ob,lo,hi in src:
        for b,other,l,h in dst:
            if np.any(hi<l) or np.any(lo>h): continue
            if fcl.collide(ob,other,request,fcl.CollisionResult()):
                hits.setdefault(a+' | '+b,[]).append(i)
floor=('/World/Room/Floor',fcl.CollisionObject(fcl.Box(8,8,1),fcl.Transform([0,0,-1.077])),np.array([-4,-4,-1.577]),np.array([4,4,-.577]))
for i in range(int(s.GetEndTimeCode())+1):
    c=UsdGeom.XformCache(i); right_i=place(right,c); body_i=place(body,c); bin_i=place(vessel,c)
    h=np.asarray(UsdGeom.BasisCurves(s.GetPrimAtPath('/World/BinHandle')).GetPointsAttr().Get(i))
    for a,b in zip(h,h[1:]):
        bin_i.append(('handle',capsule(a,b,.0035),np.minimum(a,b)-.0035,np.maximum(a,b)+.0035))
    check(right_i,body_i+bin_i+[floor],i)
    check(place(bottle,c),body_i,i)
summary={k:[min(v),max(v),len(v)] for k,v in hits.items()}
(case/'clearance.json').write_text(json.dumps({'frames':i+1,'sample_hz':20,'intersections_first_last_count':summary},indent=2))
print(json.dumps(summary))
