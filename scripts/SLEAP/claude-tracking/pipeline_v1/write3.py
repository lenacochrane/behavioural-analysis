import sys, pickle, numpy as np, csv, os
sys.path.insert(0,'/home/claude/oct13'); from paths import P
import sleap_io as sio
N=3600
def runs(mask):
    out=[];s=None
    for k,m in enumerate(mask):
        if m and s is None: s=k
        if not m and s is not None: out.append((s,k-1)); s=None
    if s is not None: out.append((s,len(mask)-1))
    return out
def merge(rs,gap):
    out=[]
    for s,e in rs:
        if out and s-out[-1][1]<=gap: out[-1]=(out[-1][0],e)
        else: out.append((s,e))
    return out
v=sys.argv[1]; outdir=sys.argv[2]
d=pickle.load(open(f'/home/claude/oct13/{v}_fix3.pkl','rb'))
X,src,detref,dets,left,contact=d['X'],d['src'],d['detref'],d['dets'],d['left'],d['contact']; N=X.shape[1]
L=sio.load_slp(P[v]['slp']); vid=L.videos[0]; sk=L.skeletons[0]
vid.replace_filename(P[v]['devmp4'],open=False)
NID=X.shape[0]; tracks=[sio.Track(name=f"track_{k}") for k in range(NID)]
byf={lf.frame_idx:lf for lf in L.labeled_frames}
lfs=[]; nfill=0; nkept=0
for f in range(N):
    insts=[]
    for k in range(NID):
        if src[k,f] in ('model','user'):
            dd=dets[f][detref[k,f]]
            cands=[i for i in byf[f].instances if (i.track.name if i.track else None)==dd['otrack'] and (type(i).__name__=='Instance')==dd['user']
                   and np.allclose(np.nan_to_num(i.numpy()),np.nan_to_num(dd['pts']))]
            assert len(cands)>=1,(v,f,k)
            inst=cands[0]; inst.track=tracks[k]; insts.append(inst); nkept+=1      # original instance object, untouched except its track
        elif src[k,f] in ('image','interp','rim'):
            insts.append(sio.Instance.from_numpy(X[k,f],skeleton=sk,track=tracks[k])); nfill+=1
    if insts: lfs.append(sio.LabeledFrame(video=vid,frame_idx=f,instances=insts))
# review list
rows=[]; sug=set()
for s,e in merge(runs(contact),15):
    rows.append((v,s,e,'both','close contact / interaction - check identities and poses')); sug.add(s)
for k in range(NID):
    filled=(src[k]=='image')|(src[k]=='interp')
    for s,e in merge(runs(filled),10):
        n_img=int((src[k,s:e+1]=='image').sum()); n_int=int((src[k,s:e+1]=='interp').sum())
        rows.append((v,s,e,f'track_{k}',f'filled missing frames ({n_img} found in image, {n_int} interpolated)')); sug.add(s)
    for s,e in runs(src[k]=='rim'):
        rows.append((v,s,e,f'track_{k}','followed along the rim (faint in the wall) - check head position')); sug.add(s)
    for s,e in runs(left[k]):
        rows.append((v,s,e,f'track_{k}','left the dish (no instances)' + (' - returns at %d'%(e+1) if e<N-1 else ''))); sug.add(s)
        if e<N-1: sug.add(e+1)
rows.sort(key=lambda r:(r[1],r[3]))
out=sio.Labels(labeled_frames=lfs,videos=[vid],skeletons=[sk],tracks=tracks,
               suggestions=[sio.SuggestionFrame(video=vid,frame_idx=int(f)) for f in sorted(sug)],provenance=L.provenance)
fn=os.path.join(outdir,os.path.basename(P[v]['dev'])); sio.save_slp(out,fn,verbose=False)
pickle.dump(rows,open(f'/home/claude/oct13/{v}_rows.pkl','wb'))
print(f"{v}: kept {nkept} original instances unchanged, added {nfill} filled instances, {len(sug)} suggestions -> {fn}")
