"""Clearance and nesting for sets of closed components, in posed millimetres.

Callers supply contact exclusions, stock tolerances, fillet profiles and an
optional seating priority. No scene names, skeleton, pigment or panel order.
"""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    from dataclasses import dataclass
    import numpy as np
    import manifold3d as mf
    from mathutils.bvhtree import BVHTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    @dataclass(frozen=True)
    class Allowance:
        gap_mm: float
        limit_mm: float
        edge_fraction: float
        offcut_limit: float
        passes: int = 4

        def __post_init__(self):
            if not (0 < self.gap_mm <= self.limit_mm and 0 < self.edge_fraction <= .5
                    and 0 <= self.offcut_limit < 1 and self.passes > 0):
                raise ValueError("无效的壳面退让尺度")

    def islands(points, faces, group, allowance):
        """Split by edge connectivity and retain both vertex and loop ancestry."""
        ij = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        graph = coo_matrix((np.ones(len(ij), dtype=np.int8), ij.T), shape=(len(points), len(points)))
        count, labels = connected_components(graph.tocsr(), directed=False)
        return [Shell(group, i, points, faces, np.flatnonzero(labels == i),
                      np.flatnonzero(labels[faces[:, 0]] == i), allowance) for i in range(count)]

    def guard(m):
        if m.status()!=mf.Error.NoError:raise ValueError(m.status())
        return m

    def solid(p,f,tool=False):
        ids=np.zeros(len(f),dtype=np.uint64) if tool else np.arange(1,len(f)+1,dtype=np.uint64)
        return guard(mf.Manifold(mf.Mesh64(np.ascontiguousarray(p,dtype=np.float64),np.ascontiguousarray(f,dtype=np.uint64),face_id=ids)))

    def space(p,f,stock):
        # Offset each supporting plane. Simple vertex normals cut across the
        # sharp, asymmetrical leaf edges and the stitched root caps.
        a,b,c=p[f].transpose(1,0,2);n=np.cross(b-a,c-a)
        area=np.linalg.norm(n,axis=1);n/=area.clip(1.e-14)[:,None]
        ids=f.ravel(); faces=np.repeat(n,3,axis=0)
        A=np.zeros((len(p),3,3)); rhs=np.zeros_like(p)
        np.add.at(A,ids,faces[:,:,None]*faces[:,None,:]);np.add.at(rhs,ids,faces)
        d=np.linalg.solve(A+np.eye(3)*.025,rhs[:,:,None])[:,:,0]
        for _ in range(10):
            gap=(1.-(d[ids]*faces).sum(1)).clip(0.)
            move=np.zeros_like(d);np.add.at(move,ids,faces*gap[:,None])
            d+=move/np.maximum(np.bincount(ids,weights=(gap>0).astype(float)),1.)[:,None]
        L=np.linalg.norm(d,axis=1).clip(.05)
        pinch=np.full(len(p),stock.gap_mm)
        lengths=np.linalg.norm(p[ids]-p[np.roll(f,1,axis=1).ravel()],axis=1)
        np.minimum.at(pinch,ids,stock.edge_fraction*lengths)
        return p+d*np.minimum(pinch,stock.limit_mm/L)[:,None]

    class Shell:
        def __init__(self,cat,i,points,faces,idx,rows,allowance):
            self.allowance=allowance
            self.label=cat+str(i);self.cat=cat;self.idx=idx;self.rows=rows
            self.p=points[idx]; self.f=np.searchsorted(idx,faces[rows])
            self.lo=self.p.min(0);self.hi=self.p.max(0)
            self.mesh=solid(self.p,self.f)
            assert self.mesh.volume()>0,self.label
            self.tree=BVHTree.FromPolygons(self.p.tolist(),self.f.tolist(),all_triangles=True)
            self.tool=None; self.mate=[]
        def cutter(self):
            if self.tool is None:self.tool=solid(space(self.p,self.f,self.allowance),self.f,True)
            return self.tool


    def score(m,vol):
        chips=sorted([p.volume() for p in m.decompose()],reverse=True)
        main=chips[0]/vol if chips else 0.
        return (max(0.,.72-main)**2+max(0.,1.-main)**2*.025+
               (float(len(chips)>1)*1.5 + (sum(map(abs,chips[1:]))/vol)**.5 if chips else 500.))

    def nesting(units, *, contact, priority, cost=score):
        # Finer shells need a bed, not a transverse cut. Carve the receiving
        # channel in the more substantial of two shells whenever possible.
        connections={l:[] for l in units}
        for i,l in enumerate(units):
            for h in units[:i]:
                if not contact(h,l) or (l.hi<h.lo).any() or (h.hi<l.lo).any():continue
                if not l.tree.overlap(h.tree):continue
                connections[l].append(h);connections[h].append(l)
        cache={}
        def trial_cut(u,tools):
            key=(u.label,tuple(h.label for h in tools))
            if key not in cache:
                solid=u.mesh if not tools else guard(mf.Manifold.batch_boolean([u.mesh]+[v.cutter() for v in tools],mf.OpType.Subtract))
                cache[key]=(cost(solid,u.mesh.volume()),solid)
            return cache[key]
        # A total order prevents voids at triple meetings. Reinsert any split
        # shell ahead of its obstructing neighbour, only if the net cost falls.
        order=sorted(units,key=priority)
        def evaluate(order):
            rank={u:i for i,u in enumerate(order)}
            return {u:trial_cut(u,[v for v in connections[u] if rank[v]<i]) for i,u in enumerate(order)}
        costs=evaluate(order)
        for _ in range(max(u.allowance.passes for u in units)):
            changed=0
            for u in sorted(units,key=lambda u:-costs[u][0]):
                if costs[u][0]<.006:continue
                start=order.index(u);best=sum(v[0] for v in costs.values());plan=None
                pts=sorted([order.index(h) for h in connections[u] if order.index(h)<start])
                for dest in pts:
                    proposal=order.copy();proposal.insert(dest,proposal.pop(start))
                    target=evaluate(proposal);loss=sum(v[0] for v in target.values())
                    if loss<best-1.e-6:plan=(proposal,target);best=loss
                if plan:order,costs=plan;changed+=1
            print("RESEAT",len(cache),changed,round(sum(r[0] for r in costs.values()),5),flush=True)
            if not changed:break
        # A tip fully buried inside an overlapped volume is a split shell.
        # Give that tip the through passage and move its obstructing seat instead.
        for body in units:
            if len(costs[body][1].decompose())<=1:continue
            best=sum(c for c,_ in costs.values());best_order=None
            for support in connections[body]:
                if order.index(support)>order.index(body):continue
                proposal=order.copy();proposal.remove(support);proposal.insert(proposal.index(body)+1,support)
                trial=evaluate(proposal);loss=sum(c for c,_ in trial.values())
                if loss<best:best_order=(proposal,trial);best=loss
            if best_order:order,costs=best_order
        for i,l in enumerate(order):
            l.mate=[h for h in connections[l] if order.index(h)<i]
            l.done=costs[l][1]
        return order



    def temper(p,f,ids,amount):
        # Dress sharp edges of a rebate with an arclength-weighted fillet.
        x=p.copy();carrier=np.zeros(len(p),bool);carrier[f[ids==0]]=True
        if not np.any(carrier):return p
        # All edges of a closed surface occur in both directions.
        src=f.ravel();target=np.roll(f,1,axis=1).ravel()
        delta=p[target]-p[src]; d=np.linalg.norm(delta,axis=1).clip(.00003)
        inverse=1./d
        total=np.bincount(src,weights=inverse,minlength=len(p))
        step=np.column_stack([np.bincount(src,weights=inverse*vec,minlength=len(p)) for vec in delta.T])
        step/=total.clip(1.e-9)[:,None]
        factor=np.minimum(amount/np.linalg.norm(step,axis=1).clip(.00001),.30)
        x[carrier]+=factor[carrier,None]*step[carrier]
        return x


    def seat(l, scales, fillets):
        # Select a clearance and fillet that remain valid after the mm -> metre
        # conversion and subsequent float skinning. Do not clip or omit a shell.
        if not l.mate:
            shape=l.done.to_mesh64()
            return shape.vert_properties.copy(),shape.tri_verts.astype(int),np.asarray(shape.face_id,int),0.,1.
        tries=[]
        for scale in scales:
            if scale==1.: candidate=l.done
            else:
                tools=[solid(t.p+scale*(space(t.p,t.f,t.allowance)-t.p),t.f,True) for t in l.mate]
                candidate=guard(mf.Manifold.batch_boolean([l.mesh]+tools,mf.OpType.Subtract))
            chips=candidate.decompose()
            if len(chips)>1:
                main=max(chips,key=lambda x:x.volume())
                waste=(candidate.volume()-main.volume())/l.mesh.volume()
                # Boolean works in closed volumes. Never leave a disconnected
                # chip at an internal seat. Reject a cut that splits the shell.
                if 0.<waste<l.allowance.offcut_limit:
                    l.offcut=float(waste);candidate=main;chips=[main]
            shape=candidate.to_mesh64();f=shape.tri_verts.astype(int);p=shape.vert_properties.copy();ids=np.asarray(shape.face_id,int)
            if not len(p):continue
            if len(chips)>1 and scale!=1.:continue
            for amount in fillets:
                q=temper(p,f,ids,amount)
                tree=to_tree(q,f)
                inside=len(internal(tree,f)); under=0
                if inside==0:
                    for w in l.mate:
                        if not hasattr(w,"physical"):w.physical=to_tree(w.p,w.f)
                        under+=len(tree.overlap(w.physical))
                score=1000*(len(chips)-1)+inside+under
                if not score:
                    l.done=candidate;return q,f,ids,amount,scale
                tries.append((score,len(tries),q,f,ids,amount,scale,candidate))
        if not tries:
            raise ValueError("未找到连通的嵌合解：" + l.label)
        best=min(tries)
        print("CHECK_EDGE",l.label,best[0],best[5],best[6],flush=True)
        l.done=best[-1];return best[2:-1]

    def internal(t,f):
        a=np.asarray(t.overlap(t),int).reshape(-1,2);a=a[a[:,0]<a[:,1]]
        return a[~np.any(f[a[:,0],:,None]==f[a[:,1],None,:],axis=(1,2))]

    def to_tree(p,f):
        return BVHTree.FromPolygons((p*.001).tolist(),f.tolist(),all_triangles=True)


    def free_rim(current, faces, crossing, inverse):
        """Resolve sub-micron folds introduced when skinning near-coincident cut walls.
        Try a single corner displacement on the evaluated one-ring first.
        The caller rechecks the entire evaluated surface after writing to bind space.
        """
        ids=np.unique(faces[crossing.ravel()])
        nearby=np.any(np.isin(faces,ids),axis=1)
        vertices,local=np.unique(faces[nearby].ravel(),return_inverse=True)
        f=local.reshape(-1,3)
        p=current[vertices].copy()
        # Work in metres, as Blender does, including single precision rounding.
        def score():
            return len(internal(to_tree(p*1000.,f),f))
        base=score()
        if not base:return None
        best=None; low=base
        for reach in (.00000045,.0000015,.000004,.000008):
            for vid in ids:
                i=np.searchsorted(vertices,vid); start=p[i].copy()
                for direction in (*np.eye(3),*-np.eye(3)):
                    p[i]=start+reach*direction
                    count=score()
                    if count<low:
                        low=count;best=(vid,inverse[vid]@(p[i]-start)*1000.)
                    p[i]=start
                    if not low:return best
            if best is not None:break
        return best
