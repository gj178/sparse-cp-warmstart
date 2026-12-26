from odbAccess import openOdb
p=r'D:\lunwen\abaqus\compile_check\tuesday_compile_check_ready.odb'
odb=openOdb(path=p, readOnly=True)
print('ODB',p)
print('STEPS', [(k, len(v.frames)) for k,v in odb.steps.items()])
print('INSTANCES', [(k,v.elements[0].type if len(v.elements) else None,len(v.elements),len(v.nodes)) for k,v in odb.rootAssembly.instances.items()])
step=odb.steps['UNIAXIAL-TENSION']; f0=step.frames[0]; fend=step.frames[-1]
print('FRAME_TIMES', [float(f.frameValue) for f in step.frames])
for label,f in [('FIRST',f0),('LAST',fend)]:
 print(label,'FIELDS', sorted(f.fieldOutputs.keys()))
 for name in sorted(f.fieldOutputs.keys()):
  fo=f.fieldOutputs[name]
  try:
   vals=fo.values
   print(' ',label,name,'type',fo.type,'n',len(vals),'components',getattr(fo,'componentLabels',None),'data0',getattr(fo,'data',None))
   if len(vals):
    v=vals[0]; print('   value0 type',type(v).__name__,'components',getattr(v,'components',None),'data',getattr(v,'data',None),'mises',getattr(v,'mises',None),'instance',getattr(getattr(v,'instance',None),'name',None),'elementLabel',getattr(v,'elementLabel',None),'nodeLabel',getattr(v,'nodeLabel',None),'integrationPoint',getattr(v,'integrationPoint',None))
  except Exception as e: print('   ERR',repr(e))
print('HISTORY REGIONS', list(step.historyRegions.keys()))
for rk,r in step.historyRegions.items():
 print(' REGION',rk,sorted(r.historyOutputs.keys()))
 for hk,h in r.historyOutputs.items():
  print('  ',hk,[(float(x[0]),float(x[1])) for x in h.data[:3]],'...',[(float(x[0]),float(x[1])) for x in h.data[-2:]],'n',len(h.data))
odb.close()
