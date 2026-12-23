"""G1 Gemini 335 离线几何检查。仅用于去畸变且已对齐到彩色图的像素。"""
import itertools
import numpy as np

K = {640: (459.826782, 460.041077, 321.798218, 239.922607),
     848: (459.826782, 460.041077, 425.798218, 239.922607)}
T_TORSO_COLOR = np.array([[0, -.5735761644, .8191522347, .101633],
                          [-1, 0, 0, 0], [0, -.8191522347, -.5735761644, .402900],
                          [0, 0, 0, 1]])

def pelvis_from_torso(yaw, roll, pitch, *, model):
    """单位为弧度。腰部轴序和偏移量分别取自 AMP USD 和 fusion 运动学。"""
    h1,h2={'amp_usd':(.035,.019),'fusion':(.044,0.)}[model]
    cy,cr,cp=np.cos([yaw,roll,pitch])
    sy,sr,sp=np.sin([yaw,roll,pitch])
    rz=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    rx=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    ry=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    t=np.eye(4)
    t[:3,:3]=rz@rx@ry
    t[:3,3]=rz@([-.0039635,0,h1]+rx@[0,0,h2])
    return t

def pixel_to_pelvis(u,v,depth_mm,width,T_pelvis_torso):
    fx,fy,cx,cy=K[width]
    if not (0<=u<width and 0<=v<480 and np.isfinite(depth_mm) and depth_mm>0):
        raise ValueError('Invalid pixel or depth')
    z=depth_mm/1000
    return (T_pelvis_torso@T_TORSO_COLOR@[(u-cx)*z/fx,(v-cy)*z/fy,z,1])[:3]

def project(p,width,T_pelvis_torso):
    fx,fy,cx,cy=K[width]
    x,y,z,_=np.linalg.solve(T_pelvis_torso@T_TORSO_COLOR,[*p,1])
    if z<=0:raise ValueError('Point behind camera')
    return np.array([cx+fx*x/z,cy+fy*y/z,z*1000])

if __name__=='__main__':
    for model in ('amp_usd','fusion'):
        t=pelvis_from_torso(0,0,0,model=model)
        print(model,'camera origin (m)',(t@T_TORSO_COLOR)[:3,3])
        for width in K:
            corners=list(itertools.product((.30,.50),(-.24,0),(.10,.32)))
            uvz=np.array([project(p,width,t) for p in corners])
            for p,q in zip(corners,uvz):
                if 0<=q[0]<width and 0<=q[1]<480:
                    np.testing.assert_allclose(pixel_to_pelvis(*q,width,t),p,atol=1e-8)
            print(width,'u,v,mm bounds',uvz.min(0).round(2),uvz.max(0).round(2))
            for p in [(.40,-.12,.21),(.30,-.24,.32),(.30,-.24,.10)]:print(p,project(p,width,t).round(2))
