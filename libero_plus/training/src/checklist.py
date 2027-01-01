# Signed levels are nominal amplitudes. Values logged separately from effective measurements.
import numpy as np,json
rows="""V01 cm 1,4,10,20 horizontal vertical axial
V02 deg 2,7,18,40 yaw pitch roll orbit aimError
V03 % 3,10,22,35 focal aspect principal
V04 mm 1,3,8,18 mountTranslation tcpCalibration
V04 deg 1,4,10,20 mountRotation
V05 deg 0.2,0.7,2,5 vibration jump drift
V06 % 0.5,2,5,10 radial tangential vignette dirt
V06 px 0.35,0.6,1.2,2.2 defocus
V07 cycle 0.05,0.2,0.5,1 exposure readout
V08 % 1,3,8,16 shot read stripe badPixel
V09 EV 0.25,0.75,1.5,2.5 exposure whiteBalance channelGain clipping lag
V10 % 10,30,50,70 samplingLoss quantization compression missing
V11 deg 8,25,50,80 incidence
V11 % 10,30,55,80 power lampDrop distance
V12 % 5,20,40,65 ambient color shadow flicker
V13 % 10,35,70,100 workspace surrounding texture contrast reflectivity
V13 cycles 2,6,18,48 frequency
V14 % 5,20,50,90 color wear label roughness specular
VP15 mm 3,10,25,50 height
VP15 deg 0.3,1,2,4 tilt
VP15 deg 1,4,9,16 yaw
VP15 mm 5,20,45,85 xy edge
VP16 diameter 0.1,0.4,1,2 independent group order relative
VP16 deg 5,20,60,150 yaw
VP17 % 2,6,12,22 size aspect contour gripGeometry
VP18 % 2,6,12,20 opening rim thickness depth support handle
VP19 % 5,20,40,65 clutter duplicate similarity occlusion
VP20 % 10,30,55,80 clearance approach path crowd edge
VP21 % 5,20,45,75 partial deflection preload
VP22 cm 1,5,12,22 eef
VP22 deg 2,7,15,28 pose configuration
VP22 mm 3,9,17,32 aperture
P23 % 10,30,60,100 mass density com inertia payload
P24 factor 1.1,1.4,2,3 grasp support torsion rolling heterogeneity
P25 ms 4.5,6,9,14 time
P25 % 5,15,30,45 damping restitution compression
P26 factor 1.1,1.4,2,3 friction damping spring breakaway end
P27 % 5,15,30,50 force closeSpeed response gain saturation
P28 mm 1,3,7,15 calibration tcp asymmetry backlash flex
P29 mm 0.3,1,3,8 position aperture bias quantization correlated
P29 deg 0.1,0.4,1,2.5 rotation
P30 cycle 0.25,1,2,4 frequency delay jitter drop
VP31 cycle 1,2,4,8 latency drop freeze asynchronous skew
P32 mm 2,6,15,35 impulse execution slip
P33 cycle 1,2,4,8 early late half miss slip release recovery
P34 tolerance 0.2,0.5,1,2 position pose misplace incomplete path neighbor occupied"""
spec={}
for line in rows.splitlines():
 code,unit,levels,*keys=line.split()
 for key in keys:spec.setdefault(int(code.lstrip('VP')), {})[key]=(code,unit,list(map(float,levels.split(','))))
def amplitude(n,t,key=None):
 s=spec[n];return s[key or next(iter(s))][2][t-1] if t else 0.
def draw(r,ids,mode='train'):
 z=np.zeros(35); tiers=np.zeros(35,dtype=np.uint8)
 for j in ids:
  t=r.integers(1,5);tiers[j]=t
  z[j]=r.choice([-1,1])*r.uniform(*((.94,.98) if mode=='new' else (.72,.94) if r.random()<.7 else (.98,1.08)))
 return z,tiers
if __name__=='__main__':json.dump(spec,open('sampling.json','w'),indent=2)
