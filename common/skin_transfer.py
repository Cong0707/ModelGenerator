"""Reproject a triangulated, posed surface back to a skinned edit mesh.

For each component the caller supplies a source mesh and BVH (mm), the new
positions, triangles and one-based source face ids. Zero marks a new cut wall.
Corner ancestry is independent of point ancestry to preserve UV islands.
"""
from __future__ import annotations

from common.runtime import NATIVE

if NATIVE:
    import bpy
    import numpy as np
    from scipy.sparse import coo_matrix

    def field(source,name,dim,dtype=np.float32):
        a=np.empty((len(source),dim),dtype=dtype)
        source.foreach_get(name,a.ravel())
        return a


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


    def reprojection(item, p, f, ids):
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

    def transfer(arm, o, m, components):
        # Resolve the effector matrix of the interpolated weights for each new vertex.
        # Inverse skinning retains every armature modifier and movable guide.
        vg=[g.name for g in o.vertex_groups]
        rows=[];cols=[];vals=[]
        for v in m.vertices:
            for g in v.groups:
                if g.weight>0:rows.append(v.index);cols.append(g.group);vals.append(g.weight)
        bind=coo_matrix((vals,(rows,cols)),shape=(len(m.vertices),len(vg))).tocsr()
        link = o.matrix_world.inverted() @ arm.matrix_world
        def joint(n):
            r=arm.pose.bones.get(n)
            if r is None or not r.bone.use_deform:return np.zeros((4,4))
            return np.array(link @ r.matrix @ r.bone.matrix_local.inverted() @ link.inverted())
        mats=np.stack([joint(n) for n in vg])
        buf=[reprojection(source, *result) for source, result in components]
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
        out.update()
        return world, int(added.sum()), int(np.diff(w.indptr).min()), sizes, np.linalg.inv(x[:,:,:3])
