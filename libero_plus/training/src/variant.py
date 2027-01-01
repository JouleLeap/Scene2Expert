from domain import *
from xml.etree import ElementTree as ET
def fmt(v):return ' '.join(f'{x:.9g}' for x in v)
def vec(el,k,n=3,v=1.):return np.fromstring(el.get(k,fmt([v]*n)),sep=' ')
def variant(e,i,level,ss,focus=None):
 # recompile XML, including collision groups, for physically matched meshes
 r=np.random.default_rng(ss);xml=e.env.model.get_xml()
 root=ET.fromstring(xml);m,d=md(e)
 q=queries(i,m)[0];b,c,ref=q;n=kinds[c]
 sign=r.choice([-1,1]);sz=sign*r.uniform(.8,1.05)*amplitude(17,level)*.01;sup=r.choice([-1,1])*r.uniform(.8,1.05)*amplitude(18,level)*.01
 a=1+np.array([sz,-.46*sz,.78*sz])
 # uniform for complicated multi-primitive supports
 supports=['basket','plate','wooden_cabinet','white_cabinet','desk_caddy','microwave','wine_rack','flat_stove']
 meshes={x.get('name'):x for x in root.iter('mesh') if x.get('name')}
 mods={}
 for body in root.iter('body'):
  name=body.get('name','')
  if not name.endswith('_main'):continue
  kind=name[:-7]
  if kind==n and n not in supports and focus in (None,17):f=a
  elif kind in supports and focus in (None,18):f=np.array([1+sup]*3)
  else:continue
  mods[name]=f.tolist()
  for el in body.iter():
   if el.tag=='joint':
    if el.get('type')=='slide' and 'range' in el.attrib:el.set('range',fmt(vec(el,'range')*f[0]))
   if el.tag not in ['geom','site','body','inertial','joint']:continue
   if 'pos' in el.attrib and el!=body:el.set('pos',fmt(vec(el,'pos')*f))
   if el.tag=='inertial':
    det=np.prod(f);el.set('mass',str(float(el.get('mass'))*det))
    if 'diaginertia' in el.attrib:el.set('diaginertia',fmt(vec(el,'diaginertia')*det*np.mean(f**2)))
   if el.tag not in ['geom','site']:continue
   A=qmat(vec(el,'quat')) if 'quat' in el.attrib else np.eye(3)
   factor=np.linalg.norm(f[:,None]*A,axis=0)
   if el.get('mesh'):
    mesh=meshes[el.get('mesh')];mesh.set('scale',fmt(vec(mesh,'scale')*factor))
   elif 'size' in el.attrib:
    size=vec(el,'size')
    if len(size)<=3:el.set('size',fmt(size*factor[:len(size)]))
 # table edge variation, paired visual and collision
 edge=amplitude(15,level,'edge')*.001*r.uniform(.8,1.05)
 for el in root.iter('geom'):
  if not focus and el.get('name') in ('table_collision','table_visual'):
   size=vec(el,'size');size[0]-=edge;el.set('size',fmt(size))
 # narrow cylindrical obstacle with a separate collision surface
 if n not in supports and not focus:
  xyz=ref.copy();xyz[2]=tasks[i]['base']
  clear=(1-amplitude(20,level)*.01)*.108
  radius=.026
  xyz[:2]+=unit(np.array([.75,0])-ref[:2])*(.054+clear+radius)
  height=(.054+clear+radius)*.84+.032+level*.012
  xyz[2]+=height/2
  body=ET.SubElement(root.find('worldbody'),'body',name='guard',pos=fmt(xyz))
  for g in (0,1):
   ET.SubElement(body,'geom',name='guard'+str(g),type='cylinder',size=fmt([radius,height*.5]),group=str(g),contype=str(1-g),conaffinity=str(1-g),rgba=fmt([.13,.115,.098,1.] if i>=30 else [.63,.45,.26,1.]))
 for el in root.iter('quality'):el.set('shadowsize','1024')
 e.env.reset_from_xml_string(ET.tostring(root,encoding='unicode'));e.env.deterministic_reset=False
 setup(e,i,True);m,d=md(e);e.env.hard_reset=True if focus else e.env.hard_reset
 return dict(size=sz*100,support=sup*100,edge=edge*1000,mods=mods)
if __name__=='__main__':
 i=int(sys.argv[1]);e=make(i,True);print(variant(e,i,4,67));m,d=md(e)
 print(m.ngeom,d.body(m.body(queries(i,m)[0][0]).name).xpos);print(e.step([0.]*6+[-1])[0]['robot0_eef_pos'])
 print(e.sim.render(128,128,camera_name='agentview').mean());e.close()
