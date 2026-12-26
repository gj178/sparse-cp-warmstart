from odbAccess import openOdb
p=r'D:\lunwen\abaqus\baseline_7grain\baseline_7grain_20261224.odb'
odb=openOdb(path=p,readOnly=True)
print('STEPS',[(k,len(v.frames)) for k,v in odb.steps.items()])
print('INSTANCES',[(k,v.elementType if hasattr(v,'elementType') else v.elements[0].type,len(v.elements),len(v.nodes)) for k,v in odb.rootAssembly.instances.items()])
print('ELEMENT_SETS',list(odb.rootAssembly.elementSets.keys()))
print('NODE_SETS',list(odb.rootAssembly.nodeSets.keys()))
step=odb.steps['Loading']; print('TIMES',[round(float(f.frameValue),6) for f in step.frames])
f=step.frames[0]; g=step.frames[-1]
print('FIELDS',sorted(g.fieldOutputs.keys()))
for name in ['S','LE','PE','PEEQ','SDV1','SDV12']:
 fo=g.fieldOutputs[name]; print(name,'type',fo.type,'values',len(fo.values),'BDB',len(getattr(fo,'bulkDataBlocks',[])) if hasattr(fo,'bulkDataBlocks') else None)
 if hasattr(fo,'bulkDataBlocks') and len(fo.bulkDataBlocks):
  b=fo.bulkDataBlocks[0]; print(' block data shape',getattr(b,'data',None).shape if hasattr(b,'data') and hasattr(b.data,'shape') else type(b.data),'elements',len(b.elementLabels),'ips',getattr(b,'integrationPoints',None)[:10] if hasattr(b,'integrationPoints') else None)
print('HISTORY_REGION_COUNT',len(step.historyRegions))
for rk in sorted(step.historyRegions.keys())[:12]:
 r=step.historyRegions[rk]; print(' ',rk,sorted(r.historyOutputs.keys()),[(hk,len(h.data),h.data[-1]) for hk,h in sorted(r.historyOutputs.items())])
odb.close()
