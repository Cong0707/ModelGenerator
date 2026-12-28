from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    """Physical hair joinery. Work on separate closed locks in posed millimetres, never on pictures."""
    from pathlib import Path
    import sys, os, time, json, itertools
    import bpy
    import numpy as np
    from mathutils.bvhtree import BVHTree
    import manifold3d as mf
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ORDER=("fringe_light","ahoge","fringe_fine","fringe","curls","face_locks","buns","crown","waves_glints","waves_silk","waves_outer","waves_side","waves_back")

    def field(source,name,dim,dtype=np.float32):
        a=np.empty((len(source),dim),dtype=dtype)
        source.foreach_get(name,a.ravel())
        return a

    def guard(m):
        if m.status()!=mf.Error.NoError:raise ValueError(m.status())
        return m

    def solid(p,f,tool=False):
        ids=np.zeros(len(f),dtype=np.uint64) if tool else np.arange(1,len(f)+1,dtype=np.uint64)
        return guard(mf.Manifold(mf.Mesh64(np.ascontiguousarray(p,dtype=np.float64),np.ascontiguousarray(f,dtype=np.uint64),face_id=ids)))

    def space(p,f):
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
        pinch=np.full(len(p),.068)
        lengths=np.linalg.norm(p[ids]-p[np.roll(f,1,axis=1).ravel()],axis=1)
        np.minimum.at(pinch,ids,.39*lengths)
        return p+d*np.minimum(pinch,.45/L)[:,None]
    class Lock:
        def __init__(self,cat,i,points,faces,idx,rows):
            self.label=cat+str(i);self.cat=cat;self.idx=idx;self.rows=rows
            self.p=points[idx]; self.f=np.searchsorted(idx,faces[rows])
            self.lo=self.p.min(0)-.1;self.hi=self.p.max(0)+.1
            self.mesh=solid(self.p,self.f)
            assert self.mesh.volume()>0,self.label
            self.tree=BVHTree.FromPolygons(self.p.tolist(),self.f.tolist(),all_triangles=True)
            self.tool=None; self.mate=[]
        def cutter(self):
            if self.tool is None:self.tool=solid(space(self.p,self.f),self.f,True)
            return self.tool

    def extract(o,dg):
        e=o.evaluated_get(dg); m=e.to_mesh(preserve_all_data_layers=True,depsgraph=dg)
        m.calc_loop_triangles(); p=field(m.vertices,"co",3).astype(float)*1000
        f=field(m.loop_triangles,"vertices",3,np.int32)
        ij=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
        graph=coo_matrix((np.ones(len(ij),dtype=np.int8),ij.T),shape=(len(p),len(p))).tocsr()
        n,gid=connected_components(graph,directed=False)
        locks=[Lock(o.name[3:],i,p,f,np.flatnonzero(gid==i),np.flatnonzero(gid[f[:,0]]==i)) for i in range(n)]
        return e,m,locks

    def resolve(s):
        objs=[s.objects["gh_"+k] for k in ORDER]
        for o in objs:
            assert np.allclose(np.asarray(o.matrix_world),np.eye(4))
            for mod in o.modifiers:
                assert mod.type in ("SUBSURF","ARMATURE")
                mod.show_viewport=mod.show_render
                if mod.type=="SUBSURF":mod.levels=mod.render_levels
        bpy.context.view_layer.update()
        dg=bpy.context.evaluated_depsgraph_get()
        return {o:extract(o,dg) for o in objs}


    def score(m,vol):
        chips=sorted([p.volume() for p in m.decompose()],reverse=True)
        main=chips[0]/vol if chips else 0.
        return (max(0.,.72-main)**2+max(0.,1.-main)**2*.025+
               (float(len(chips)>1)*1.5 + (sum(map(abs,chips[1:]))/vol)**.5 if chips else 500.))

    def layer(units,within=False):
        # Finer locks need a bed, not a transverse cut. Carve the receiving
        # channel in the more substantial of two locks whenever possible.
        connections={l:[] for l in units}
        for i,l in enumerate(units):
            for h in units[:i]:
                if (h.cat==l.cat and (not within or h.cat=="fringe")) or (l.hi<h.lo).any() or (h.hi<l.lo).any():continue
                if not l.tree.overlap(h.tree):continue
                connections[l].append(h);connections[h].append(l)
        cache={}
        def test(u,tools):
            key=(u.label,tuple(h.label for h in tools))
            if key not in cache:
                solid=u.mesh if not tools else guard(mf.Manifold.batch_boolean([u.mesh]+[v.cutter() for v in tools],mf.OpType.Subtract))
                cache[key]=(score(solid,u.mesh.volume()),solid)
            return cache[key]
        # A total order prevents voids at triple meetings. Reinsert any split
        # lock ahead of its obstructing neighbour, only if the net cost falls.
        order=sorted(units,key=lambda l:(l.mesh.volume()**.5/(1.+.001*(l.hi[2]-l.lo[2])),l.label))
        def evaluate(order):
            rank={u:i for i,u in enumerate(order)}
            return {u:test(u,[v for v in connections[u] if rank[v]<i]) for i,u in enumerate(order)}
        costs=evaluate(order)
        for _ in range(4):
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
        # A tip fully buried inside an overlapped volume is a split lock.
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


    def weights(tri,x):
        """Triangle barycentrics. Nearest points on the old skin for new recess walls."""
        a,b,c=tri.transpose(1,0,2); e=b-a;f=c-a;v=x-a
        def dot(q,r):return (q*r).sum(1)
        g,h,i,j,k=dot(e,e),dot(e,f),dot(f,f),dot(e,v),dot(f,v)
        den=(g*i-h*h).clip(1.e-18)
        u=(j*i-k*h)/den;w=(k*g-j*h)/den
        bary=np.column_stack((1-u-w,u,w)).clip(0.,1.)
        return bary/bary.sum(1,keepdims=True).clip(1.e-12)

    def matrix_at(mapping,fac,total):
        return coo_matrix((fac.ravel(),(np.repeat(np.arange(len(mapping)),3),mapping.ravel())),shape=(len(mapping),total)).tocsr()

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


    def seat(l):
        # Select a clearance and fillet that remain valid after the mm -> metre
        # conversion and subsequent float skinning. Do not clip or omit a lock.
        if not l.mate:
            shape=l.done.to_mesh64()
            return shape.vert_properties.copy(),shape.tri_verts.astype(int),np.asarray(shape.face_id,int),0.,1.
        tries=[]
        # Roll the leading edge of the crown seam where it receives the temple fine lock.
        base=(.92,.82,.52) if l.label=="crown1" else ()
        for scale in base+(1.,.68,1.27,.84,1.53,.51,1.12,1.92,.34,2.38):
            if scale==1.: candidate=l.done
            else:
                tools=[solid(t.p+scale*(space(t.p,t.f)-t.p),t.f,True) for t in l.mate]
                candidate=guard(mf.Manifold.batch_boolean([l.mesh]+tools,mf.OpType.Subtract))
            chips=candidate.decompose()
            if len(chips)>1:
                main=max(chips,key=lambda x:x.volume())
                waste=(candidate.volume()-main.volume())/l.mesh.volume()
                # Boolean works in closed volumes. Never leave a disconnected
                # chip at an internal seat. Reject a cut that splits the lock.
                if 0.<waste<.0001:
                    l.offcut=float(waste);candidate=main;chips=[main]
            shape=candidate.to_mesh64();f=shape.tri_verts.astype(int);p=shape.vert_properties.copy();ids=np.asarray(shape.face_id,int)
            if not len(p):continue
            if len(chips)>1 and scale!=1.:continue
            fillets=(.00085,.00145,.00043,.0021) if base else (.00055,.0011,.00027,.0022)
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
        best=min(tries)
        print("CHECK_EDGE",l.label,best[0],best[5],best[6],flush=True)
        l.done=best[-1];return best[2:-1]

    def internal(t,f):
        a=np.asarray(t.overlap(t),int).reshape(-1,2);a=a[a[:,0]<a[:,1]]
        return a[~np.any(f[a[:,0],:,None]==f[a[:,1],None,:],axis=(1,2))]

    def to_tree(p,f):
        return BVHTree.FromPolygons((p*.001).tolist(),f.tolist(),all_triangles=True)

    def reprojection(item):
        p,f,ids,_,_=item.prepared
        face=ids-1
        added=(face<0)
        assert not (face>=len(item.f)).any()
        # Each exterior triangle carries its original face index, including split UV seams.
        nearest=np.full(len(p),-1,int);nearpt=p.copy()
        nearest[f[~added]]=face[~added,None]
        for i in np.flatnonzero(nearest<0):
            hit,_,j,_=item.tree.find_nearest(p[i]);nearpt[i]=hit;nearest[i]=j
        tri=item.p[item.f[nearest]]
        bary=weights(tri,nearpt)
        face[added]=nearest[f[added,0]]
        corner=weights(item.p[item.f[np.repeat(face,3)]],p[f.ravel()])
        corner.reshape(-1,3,3)[added]=bary[f[added]]
        old=item.idx[item.f[nearest]]
        source=np.repeat(item.rows[face],3)
        source.reshape(-1,3)[added]=item.rows[nearest[f[added]]]
        return p*.001, f, old, bary, source, corner, added

    def write_piece(s,o,m,locks):
        # Resolve the effector matrix of the interpolated weights for each new vertex.
        # Inverse skinning retains every armature modifier and movable guide.
        vg=[g.name for g in o.vertex_groups]
        rows=[];cols=[];vals=[]
        for v in m.vertices:
            for g in v.groups:
                if g.weight>0:rows.append(v.index);cols.append(g.group);vals.append(g.weight)
        bind=coo_matrix((vals,(rows,cols)),shape=(len(m.vertices),len(vg))).tocsr()
        arm=s.objects["RIG"];link=arm.matrix_world
        def joint(n):
            r=arm.pose.bones.get(n)
            if r is None or not r.bone.use_deform:return np.zeros((4,4))
            return np.array(link @ r.matrix @ r.bone.matrix_local.inverted() @ link.inverted())
        mats=np.stack([joint(n) for n in vg])
        buf=[reprojection(l) for l in locks]
        sizes=[len(b[0]) for b in buf]; offsets=np.cumsum([0]+sizes)
        faces=np.vstack([v[1]+i for v,i in zip(buf,offsets)])
        world,_,orig,fac,source,uv,added=[np.concatenate(z) for z in zip(*buf)]
        loops=field(m.loop_triangles,"loops",3,np.int32)
        vmat=matrix_at(orig,fac,len(m.vertices));cmat=matrix_at(loops[source],uv,len(m.loops))
        w=(vmat@bind).tocsr();w.eliminate_zeros();w.sort_indices()
        x=(w@mats.reshape(-1,16)).reshape((-1,4,4));norm=x[:,3,3]
        if norm.min()<.97:raise ValueError((o.name,vg[:4],norm.min(),norm.max()))
        x=x[:,:3,:]/norm[:,None,None]
        xyz=np.linalg.solve(x[:,:,:3],(world-x[:,:,3])[:,:,None])[:,:,0]
        # Replacement remains a rigged editable closed object in rest space.
        out=bpy.data.meshes.new(o.data.name+"_fitted")
        out.from_pydata(xyz.tolist(),[],faces.tolist(),shade_flat=False)
        out.update()
        if out.validate(verbose=False):raise ValueError("invalid joint topology: "+o.name)
        for mat in o.data.materials:out.materials.append(mat)
        for attr in m.attributes:
            if attr.name[0]=="." or attr.name in ("position","sharp_face","material_index","sharp_edge","crease_edge"):continue
            if attr.domain not in ("POINT","CORNER") or attr.data_type not in ("FLOAT","FLOAT_VECTOR","FLOAT2"):continue
            dim={"FLOAT":1,"FLOAT_VECTOR":3,"FLOAT2":2}[attr.data_type]
            key="value" if dim==1 else "vector"
            source_val=field(attr.data,key,dim)
            interp=cmat if attr.domain=="CORNER" else vmat
            data=(interp@source_val).astype(np.float32)
            dest=out.attributes.new(attr.name,attr.data_type,attr.domain)
            dest.data.foreach_set(key,data.ravel())
        if "UV" in out.uv_layers:out.uv_layers.active=out.uv_layers["UV"]
        # The cut wall receives its own geometric normals; maintain the original
        # subdivided loop normals on the outside instead of shading it as an edge.
        nl=cmat@field(m.corner_normals,"vector",3)
        nl=np.einsum("nji,nj->ni",x[faces.ravel(),:,:3],nl)
        nl/=np.linalg.norm(nl,axis=1,keepdims=True).clip(1.e-14)
        if np.any(added):nl[np.repeat(added,3)]=np.repeat(field(out.polygons,"normal",3)[added],3,axis=0)
        out.normals_split_custom_set(nl.astype(np.float32))
        groups=vg[:]
        o.data=out
        for mod in list(o.modifiers):
            if mod.type=="SUBSURF":o.modifiers.remove(mod)
        if not len(o.vertex_groups):
            for name in groups:o.vertex_groups.new(name=name)
        assert [g.name for g in o.vertex_groups]==groups
        wr=w.tocsc()
        for i,g in enumerate(o.vertex_groups):
            a,b=wr.indptr[i:i+2]
            if b>a:
                for j,q in zip(wr.indices[a:b].tolist(),wr.data[a:b].tolist()):g.add([j],q,"REPLACE")
        o["v8_mortise"]=len(locks)
        out.update()
        return world, int(added.sum()), int(np.diff(w.indptr).min()),sizes

    def dress(s,check,report):
        """Round the rim of a recessed wall, on its original strand only.
        Always test the actual skin after each pass, never a filtered triangle list.
        """
        here={};history=[]
        for obj in check:
            m=obj.data; m.calc_loop_triangles()
            f=field(m.loop_triangles,"vertices",3,np.int32)
            sizes=report["parts"][obj.name]["strand_sizes"]
            ends=np.cumsum([0]+sizes)
            first=np.searchsorted(f[:,0],ends)
            assert ends[-1]==len(m.vertices)
            here[obj]=(f,ends,first,field(m.vertices,"co",3).astype(float))
        for it in range(16):
            bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
            todo=[]
            for obj,(f,ends,first,rest) in here.items():
                p=field(obj.evaluated_get(dg).data.vertices,"co",3).astype(float)
                hit=internal(to_tree(p*1000.,f),f)
                if not len(hit):continue
                keys=np.searchsorted(ends[1:],f[hit,0],side="right")
                hit=hit[keys[:,0]==keys[:,1]]
                if len(hit):todo.append((obj,hit))
            history.append({o.name:len(h) for o,h in todo})
            print("JOINT_EDGES",it,history[-1],flush=True)
            if not todo:break
            here={o:here[o] for o,hit in todo}
            for obj,hit in todo:
                f,ends,first,rest=here[obj]
                pts=field(obj.data.vertices,"co",3).astype(float)*1000.
                ids=np.unique(f[hit.ravel()]);rim=np.any(np.isin(f,ids),axis=1)
                indices,local=np.unique(f[rim].ravel(),return_inverse=True)
                tmp=temper(pts[indices],local.reshape(-1,3),np.zeros(rim.sum(),int),(.00060,.00085,.00033,.0011,.00035,.00175,.00053,.0021)[it%8])
                pts[ids]=tmp[np.searchsorted(indices,ids)]
                obj.data.vertices.foreach_set("co",(pts*.001).astype(np.float32).ravel());obj.data.update()
        report["rim_dressing"]=history
        return history[-1]

    def fit(s,out,within=False):
        t=time.perf_counter();data=resolve(s);units=sum([z[2] for z in data.values()],[])
        order=layer(units,within)
        report={"locks":len(units),"within":within,"parts":{},"joints":{},"order":[u.label for u in order]}
        for u in units:
            u.prepared=seat(u)
            report["joints"][u.label]={"fillet_mm":u.prepared[-2],"allowance_scale":u.prepared[-1],"offcut_ratio":getattr(u,"offcut",0.),"receives":[v.label for v in u.mate],"volume_ratio":u.done.volume()/u.mesh.volume(),"pieces":[q.volume()/u.mesh.volume() for q in u.done.decompose()]}
            assert u.done.volume()>0
        check={}
        for o,(e,m,locks) in data.items():
            # Materialize the smoothed cheek bed of the spring clip too. Its old
            # unsmoothed cage extends .36 mm farther than the final contact surface.
            if o.name!="gh_curls" and not any(l.mate for l in locks):continue
            world,cut,count,sizes=write_piece(s,o,m,locks)
            check[o]=world
            print("MORTISE",o.name,len(world),cut,count,round(time.perf_counter()-t,2),flush=True)
            report["parts"][o.name]={"cut_faces":cut,"vertices":len(world),"min_weights":count,"strand_sizes":sizes}
        dress(s,check,report)
        bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
        for o,wp in check.items():
            final=field(o.evaluated_get(dg).data.vertices,"co",3)
            err=np.linalg.norm(final-wp,axis=1)*1000
            report["parts"][o.name]["max_error_mm"]=float(err.max())
            print("REPROJECT",o.name,round(err.max(),6),flush=True)
            assert err.max()<.035,err.max()
        (out/"joinery.json").write_text(json.dumps(report,indent=1),encoding="utf8")
        print("JOINTS_DONE",time.perf_counter()-t,flush=True)
        return report
