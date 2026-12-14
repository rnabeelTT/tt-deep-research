"""cmp2.py dir tagA tagB: compare greedy replays ignoring tool-call ids"""
import json,sys,re
d,a,b=sys.argv[1:4]
A,B=json.load(open(f'{d}/{a}.json')),json.load(open(f'{d}/{b}.json'))
def norm(x):
    t=json.dumps([x.get('reasoning'),x.get('content'),[ (c['function']['name'],c['function']['arguments']) for c in (x.get('tools') or [])]])
    return t
same=0
for k in sorted(A):
    x,y=norm(A[k]),norm(B.get(k,{}))
    if x==y: same+=1; continue
    j=next(i for i in range(min(len(x),len(y))+1) if i==min(len(x),len(y)) or x[i]!=y[i])
    print(f'  {k}: differs at {j}/{len(x)}: {x[j:j+60]!r} vs {y[j:j+60]!r}')
print(f'identical(no ids) {same}/{len(A)}')
