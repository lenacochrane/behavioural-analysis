import json, glob
A={}
for fn in glob.glob('/home/claude/oct13/*_arena.json'): A[fn.split('/')[-1][:-11]]=json.load(open(fn))
json.dump(A,open('/home/claude/oct13/arena.json','w')); print(len(A))
