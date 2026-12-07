"""Project observed static room surfaces from frame 1090 onto coarse planes."""
import cv2
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade

def add_static_surfaces(stage,root,camera,k):
    photo=cv2.imread(str(root/"real_head/1090.jpg"))
    cv2.imwrite(str(root/"room_reference.jpg"),photo)
    mat=UsdShade.Material.Define(stage,"/World/Room/CapturedMaterial")
    def shader(name,kind):
        obj=UsdShade.Shader.Define(stage,str(mat.GetPath())+"/"+name);obj.CreateIdAttr(kind);return obj
    st=shader("ST","UsdPrimvarReader_float2");st.CreateInput("varname",Sdf.ValueTypeNames.Token).Set("st")
    tex=shader("Reference","UsdUVTexture");tex.CreateInput("file",Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./room_reference.jpg"))
    tex.CreateInput("st",Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(),"result")
    surf=shader("Surface","UsdPreviewSurface");surf.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(),"rgb")
    surf.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.98)
    surf.CreateInput("specularColor",Sdf.ValueTypeNames.Color3f).Set((0,0,0));surf.CreateInput("useSpecularWorkflow",Sdf.ValueTypeNames.Int).Set(1)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),"surface")
    # Masks are in 540 px source coordinates. Leave robot, bin and both bottles to the animated models.
    dynamic=[[(0,504),(66,493),(127,398),(159,367),(179,341),(229,335),(236,356),(280,344),(292,382),(283,419),(225,424),(211,405),(191,417),(154,476),(134,539),(0,539)],
             [(342,537),(346,457),(350,407),(362,385),(381,389),(393,416),(399,378),(417,379),(430,429),(539,522),(539,539)],
             [(142,539),(174,477),(199,431),(284,426),(327,447),(356,502),(377,539)],
             [(310,342),(334,339),(335,380),(310,386)]]
    def face(name,poly,p0,normal,exclude=False):
        mask=np.zeros(photo.shape[:2],np.uint8);cv2.fillPoly(mask,[np.int32(poly)],1)
        if exclude:
            for outline in dynamic: cv2.fillPoly(mask,[np.int32(outline)],0)
        mask=cv2.erode(mask,np.ones((5,5),np.uint8))
        uv=np.array([(x,y) for y in range(2,539,4) for x in range(2,539,4)])
        nx=len(range(2,539,4)); rays=(camera[:3,:3] @ np.linalg.solve(k,np.c_[uv,np.ones(len(uv))].T)).T
        normal=np.array(normal,float);orig=camera[:3,3];denom=rays@normal
        depth=np.divide(np.dot(np.array(p0)-orig,normal),denom,out=np.full(len(uv),-1.),where=np.abs(denom)>1.e-6)
        valid=(mask[uv[:,1],uv[:,0]]!=0)&(depth>.05)&(depth<12.)
        ids=np.arange(len(uv)).reshape(-1,nx)
        corners=np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]],axis=-1).reshape(-1,4)
        faces=corners[valid[corners].all(1)][:,::-1]
        used,remap=np.unique(faces.ravel(),return_inverse=True)
        points=(orig+rays[used]*(depth[used,None]-.003)).astype(np.float32)
        geom=UsdGeom.Mesh.Define(stage,"/World/Room/Captured"+name)
        geom.CreatePointsAttr(points);geom.CreateFaceVertexCountsAttr([4]*len(faces));geom.CreateFaceVertexIndicesAttr(remap.astype(np.int32))
        geom.CreateDoubleSidedAttr(True);geom.CreateSubdivisionSchemeAttr("none")
        coords=(uv[used].astype(np.float32)+.5)/540;coords[:,1]=1-coords[:,1]
        UsdGeom.PrimvarsAPI(geom).CreatePrimvar("st",Sdf.ValueTypeNames.TexCoord2fArray,"vertex").Set(coords)
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    face("Wall",[(106,0),(384,0),(323,260),(245,240),(240,190),(165,139),(140,85)],(1.59,-.45,0),(.62,-.26,0))
    face("Seat",[(0,253),(63,216),(156,132),(186,167),(237,186),(238,197),(0,487)],(0,0,-.133),(0,0,1),True)
    face("FarHall",[(405,0),(513,0),(466,113),(378,118)],(4.7,0,0),(1,0,0))

def floor_atlas(root, source, camera, k, z):
    """Orthoproject the visible floor. Use neutral planks beyond its measured extent."""
    w,h=1536,1408
    x,y=np.meshgrid(np.linspace(-2,4,w),np.linspace(2.5,-3,h))
    pts=np.stack([x,y,np.full_like(x,z),np.ones_like(x)],axis=-1)
    optical=pts@np.linalg.inv(camera).T
    image=optical[:,:,:3]@k.T
    u,v=(image[:,:,:2]/np.maximum(image[:,:,2:],1.e-7)).astype(np.float32).transpose(2,0,1)
    observed=cv2.remap(source,u,v,cv2.INTER_LINEAR)
    mask=np.zeros(source.shape[:2],np.uint8)
    boundary=[(60,535),(245,241),(322,262),(378,126),(454,127),(493,204),(490,241),(537,288),(539,539)]
    cv2.fillPoly(mask,[np.int32(boundary)],255)
    # Exclude moving bodies, their silhouettes, the bin and the two bottles.
    exclusions=[[(0,535),(74,488),(155,358),(190,337),(227,328),(291,340),(300,392),(287,429),(208,434),(159,482),(134,539)],
                [(135,539),(177,467),(194,421),(285,419),(334,444),(392,539)],[(337,539),(343,440),(350,379),(380,377),(392,397),(393,373),(420,373),(441,427),(539,505),(539,539)],
                [(307,338),(339,338),(338,384),(304,390)]]
    for poly in exclusions: cv2.fillPoly(mask,[np.int32(poly)],0)
    valid=cv2.remap(mask,u,v,cv2.INTER_NEAREST)
    alpha=np.clip(cv2.distanceTransform(valid,cv2.DIST_L2,3)/25,0,1)[:,:,None]
    theta=-.41
    a=x*np.cos(theta)+y*np.sin(theta);b=-x*np.sin(theta)+y*np.cos(theta)
    board=np.floor(b/.17)
    grain=2*np.sin(25*b+.45*np.sin(2*a))+1.15*np.sin(b*205+a*1.4)+np.sin(board*18.2)
    seams=(np.mod(b,.17)<.0025)*4 + (np.mod(a+board*.293,1.22)<.003)*3
    noise=np.random.default_rng(7).normal(0,.8,x.shape)
    neutral=np.array([72,76,77])+ (grain-seams+noise)[:,:,None]
    atlas=np.clip(observed*alpha+neutral*(1-alpha),0,255).astype('uint8')
    cv2.imwrite(str(root/"floor.jpg"),atlas,[cv2.IMWRITE_JPEG_QUALITY,91])
