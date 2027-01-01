import numpy as np
kinds='alphabet_soup tomato_sauce milk orange_juice ketchup bbq_sauce salad_dressing butter cream_cheese chocolate_pudding akita_black_bowl porcelain_mug white_yellow_mug wine_bottle moka_pot black_book plate basket wooden_cabinet flat_stove white_cabinet desk_caddy microwave wine_rack'.split()
z0=np.array([.0384,.0384,.0697,.0697,.0724,.0546,.0727,.0087,.0089,.0131,-.0016,-.0024,0,-.0011,.066,-.004,.0025,-.005,.005,.005,.005,0,.02,.02])
def camera(p,T,h,agent):
 if not agent:return p+T@np.array([.05,0,-.097]),T[:,[1,0,2]]*[1,1,-1],83.406
 if h<.6:
  return np.array([.896577,0,.65]) if h==0 else np.array([.606577,0,.96]),np.array([[0,-.52877,.848765],[1,0,0],[0,.848765,.52877]]),154.51
 return np.array([.458613 if h==.887 else .658613,0,1.61035]),np.array([[0,-.628266,.777998],[1,0,0],[0,.777998,.628266]]),154.51
def proj(cam,xyz):
 P,M,f=cam;x,y,z=(xyz-P)@M
 return np.array([64-f*x/min(-.05,z),64-f*y/min(-.05,z),-z])
def unproj(cam,uv,h):
 P,M,f=cam;v=M@np.r_[(np.array(uv)-64)/f,-1.]
 return P+v*((h-P[2])/min(-.15,v[2]))
