"""Approximate bathymetry from GPS NED + sonar fan data.

Assumptions: 52-degree tilt is from vertical; sonar angle_rad is fan angle
from the tilted central ray, and fan plane is across-track. GPS down is
interpreted as depth of sonar origin relative to the chosen NED datum.
GPS has no timestamps, so pings are uniformly distributed by sequence.
This is a geometry hypothesis, NOT a calibrated bathymetric reconstruction.
"""
import argparse
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ap=argparse.ArgumentParser()
ap.add_argument('--gps',default='gps_ned.csv')
ap.add_argument('--sonar',default='first_sonar_read1.csv')
ap.add_argument('--prefix',default='bathymetry_negative_range')
ap.add_argument('--tilt-deg',type=float,default=52.)
ap.add_argument('--side',type=int,choices=[-1,1],default=1)
ap.add_argument('--cell',type=float,default=.25)
ap.add_argument('--tilt-reference',choices=['vertical','horizontal'],default='vertical')
ap.add_argument('--min-count',type=int,default=2)
a=ap.parse_args()
if a.cell<=0: ap.error('cell must be positive')
gps=pd.read_csv(a.gps,header=None,names=['north','east','down']).apply(pd.to_numeric,errors='coerce').dropna()
sonar=pd.read_csv(a.sonar,usecols=['ping_number','angle_rad','range_m']).dropna()
sonar=sonar[sonar.range_m>0].copy()
ids=np.sort(sonar.ping_number.unique())
ping_index=pd.Series(np.arange(len(ids)),index=ids)
p=sonar.ping_number.map(ping_index).to_numpy()
# Uniform chronological ping positions, interpolated between consecutive GPS samples
progress=p/(len(ids)-1)*(len(gps)-1)
x=np.arange(len(gps))
e=np.interp(progress,x,gps.east)
n=np.interp(progress,x,gps.north)
d=np.interp(progress,x,gps.down)
# Estimate tangent of trajectory; local right vector = (north component, -east component)
ns=gaussian_filter1d(gps.north.to_numpy(),3)
es=gaussian_filter1d(gps.east.to_numpy(),3)
dn=np.gradient(ns); de=np.gradient(es)
speed=np.hypot(dn,de)
valid=speed>max(speed.max()*0.001,1e-8)
if not valid.any(): raise ValueError('GPS trajectory has no usable heading')
un=np.interp(x,x[valid],dn[valid]/speed[valid])
ue=np.interp(x,x[valid],de[valid]/speed[valid])
heading=np.unwrap(np.arctan2(ue,un))
h=np.interp(progress,x,heading)
# Fan beam angle relative to down vertical, tilted to one side.
beam=np.deg2rad(a.tilt_deg)+sonar.angle_rad.to_numpy() if a.tilt_reference=='vertical' else np.deg2rad(90-a.tilt_deg)+sonar.angle_rad.to_numpy()
r=-sonar.range_m.to_numpy()  # Use NEGATIVE of recorded range for both horizontal and vertical offsets
horizontal=r*np.sin(beam)*a.side
vertical=r*np.cos(beam)
# Right unit vector in E,N = (cos heading, -sin heading)
sonar['hit_east']=e+horizontal*np.cos(h)
sonar['hit_north']=n-horizontal*np.sin(h)
sonar['depth_below_datum']=d+vertical
sonar['origin_east']=e
sonar['origin_north']=n
# Grid medians and standard deviations, minimum 2 returns for a spread estimate.
sonar['cell_e']=np.floor(sonar.hit_east/a.cell).astype('int32')
sonar['cell_n']=np.floor(sonar.hit_north/a.cell).astype('int32')
g=sonar.groupby(['cell_n','cell_e']).depth_below_datum.agg(median='median',std=lambda s:s.std(ddof=0),count='size').reset_index()
g=g[g['count']>=a.min_count].copy()
if g.empty: raise ValueError('No cells passed min-count')
g['east_center']=(g.cell_e+.5)*a.cell
g['north_center']=(g.cell_n+.5)*a.cell
g.to_csv(a.prefix+'_grid.csv',index=False)
# Plot with pcolormesh-compatible imshow extent
emin,emax=g.cell_e.min(),g.cell_e.max(); nmin,nmax=g.cell_n.min(),g.cell_n.max()
shape=(nmax-nmin+1,emax-emin+1)
med=np.full(shape,np.nan);std=np.full(shape,np.nan)
ii=(g.cell_n-nmin).to_numpy();jj=(g.cell_e-emin).to_numpy()
med[ii,jj]=g['median'];std[ii,jj]=g['std']
extent=[emin*a.cell,(emax+1)*a.cell,nmin*a.cell,(nmax+1)*a.cell]
fig,axes=plt.subplots(1,2,figsize=(16,7),constrained_layout=True)
for ax,z,title,cmap,lab in zip(axes,[med,std],['Seabed depth, median per 0.25 m cell (approximate)','Spread of soundings per cell'],['viridis_r','magma'],['Depth relative to NED datum [m]','Sounding std in cell [m]']):
 im=ax.imshow(z,origin='lower',extent=extent,interpolation='nearest',cmap=cmap,aspect='equal')
 ax.plot(gps.east,gps.north,'k-',lw=1.3,label='GPS trajectory')
 ax.scatter(gps.east.iloc[0],gps.north.iloc[0],c='black',marker='s',s=25,label='GPS start')
 ax.set(xlabel='East [m]',ylabel='North [m]',title=title)
 ax.grid(alpha=.2);ax.legend(loc='lower right',fontsize=8)
 fig.colorbar(im,ax=ax,label=lab,shrink=.8)
fig.savefig(a.prefix+'.png',dpi=160)
print(f'GPS fixes: {len(gps)}, pings: {len(ids)}, sonar samples: {len(sonar)}, occupied cells: {len(g)}')
print(f'Saved {a.prefix}.png and {a.prefix}_grid.csv')
print('Caution: tilt convention, sonar origin depth and time alignment are assumptions.')