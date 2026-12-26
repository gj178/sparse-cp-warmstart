from odbAccess import openOdb
import numpy as np
o=openOdb(r'D:\lunwen\abaqus\baseline_7grain\baseline_7grain_20261224.odb',readOnly=True)
n=np.array([x.coordinates for x in o.rootAssembly.instances['DREAM3D-1'].nodes],float)
print('NODE_COORD_MIN',n.min(axis=0)); print('NODE_COORD_MAX',n.max(axis=0)); print('EXTENTS',n.max(axis=0)-n.min(axis=0)); print('UNIQUE_X',len(np.unique(np.round(n[:,0],8))),'UNIQUE_Y',len(np.unique(np.round(n[:,1],8))),'UNIQUE_Z',len(np.unique(np.round(n[:,2],8))))
o.close()
