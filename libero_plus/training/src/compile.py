import json,glob,os,re
tasks=[]
for i,f in enumerate(sorted(glob.glob('/opt/source/libero/libero/bddl_files/*/*.bddl'))):
 d=json.load(open(f'survey/{i}.json'));s=['Long','Goal','Object','Spatial'][i//10]
 text=re.sub('.*SCENE[0-9]+_','',os.path.basename(f)[:-5]).replace('_',' ')
 init={a[1]:a[2] for a in d['init'] if len(a)>2}
 goals=d['go']
 def center(n):
  return d['s'][init[n]][0][:2]
 h=0 if s=='Object' else .4368 if 4<=i<=8 else .887 if i==9 else .9
 steps=[]
 if i in (0,19):steps.append(['turn',center('flat_stove_1')])
 if i in (10,11):steps.append(['open',center('wooden_cabinet_1'), 'middle' if i==10 else 'top'])
 if i==12:steps.append(['push',center('plate_1'),[-.05,.21]])
 for j,(a,n,*end) in enumerate(goals):
  if a not in ('on','in') or i==12:continue
  k=end[0]
  pick={32:[.094,-.124,.161],36:[.07,.03,.019],37:[-.2,.2,.036],38:[-.26,-.14,.031],39:[.02,-.285,.228]}.get(i)
  if pick is None:pick=center(n)+[0]
  if k in init:drop=center(k)+[.012 if k.startswith('plate') else .055]
  elif 'basket' in k:drop=center('basket_1')+[.155]
  elif 'cook' in k:
   x,y=center('flat_stove_1');drop=[x+.15,y,.032]
   if i==3:drop[0]+=(1-2*j)*.044
  else:drop={1:[0,.127,.029],2:[-.035,.33,.037],8:[.15,.1,.002],9:[-.433,-.15,.18],11:[.03,-.086,.164],15:[.03,-.25,.228],17:[-.26,-.17,.25],18:[.03,-.25,.228]}[i]
  if i==5:drop[0]+=(1-2*j)*.031
  steps.append(['move',n[:-2],pick,k,drop,init[n]])
 if i==1:steps.append(['close_drawer'])
 if i==2:steps.append(['close_door'])
 tasks.append(dict(suite=s,language=text,bddl=d['instruction'],base=h,steps=steps))
json.dump(tasks,open('deploy/tasks.json','w'),indent=1)
