from odbAccess import openOdb
o=openOdb(r'D:\lunwen\abaqus\baseline_7grain\baseline_7grain_20261224.odb',readOnly=True)
i=o.rootAssembly.instances['DREAM3D-1']
print('instance sets',list(i.elementSets.keys()))
for k,v in i.elementSets.items():
 try: print(k,len(v.elements),[e.label for e in v.elements[:5]])
 except Exception as e: print(k,repr(e))
print('node set sizes',[(k,len(v.nodes)) for k,v in o.rootAssembly.nodeSets.items()])
for k,v in i.nodeSets.items(): print('instance node set',k,len(v.nodes))
o.close()
