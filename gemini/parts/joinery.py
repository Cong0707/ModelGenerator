"""Fit each closed lock independently. Author the grouping and seating priorities here."""
from __future__ import annotations
from common.runtime import NATIVE

if NATIVE:
    import time
    import bpy
    import numpy as np
    from common import evidence
    from common.shell_joint import Allowance, islands, internal, nesting, seat, temper, free_rim, to_tree
    from common.skin_transfer import field, transfer

    STOCK = Allowance(gap_mm=.068, limit_mm=.45, edge_fraction=.39, offcut_limit=.0001)
    CUTS = (1., .68, 1.27, .84, 1.53, .51, 1.12, 1.92, .34, 2.38)
    FILLETS = (.00055, .0011, .00027, .0022)
    # A shallower leading cut keeps the delicate parting ridge connected.
    SEATS = {"crown1": ((.92, .82, .52) + CUTS, (.00085, .00145, .00043, .0021))}
    ORDER=("fringe_light","ahoge","fringe_fine","fringe","curls","face_locks","buns","crown","waves_glints","waves_silk","waves_outer","waves_side","waves_back")

    def priority(lock):
        height = lock.hi[2] - lock.lo[2] + .2
        return lock.mesh.volume()**.5 / (1. + .001*height), lock.label

    def extract(o,dg):
        e=o.evaluated_get(dg); m=e.to_mesh(preserve_all_data_layers=True,depsgraph=dg)
        m.calc_loop_triangles(); p=field(m.vertices,"co",3).astype(float)*1000
        f=field(m.loop_triangles,"vertices",3,np.int32)
        return e, m, islands(p, f, o.name[3:], STOCK)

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



    def dress(s,check,report,reverse):
        """Round the rim of a recessed wall, on its original strand only.
        Always test the actual skin after each pass, never a filtered triangle list.
        """
        here={};history=[]
        for obj in check:
            m=obj.data; m.calc_loop_triangles()
            f=field(m.loop_triangles,"vertices",3,np.int32)
            sizes=report["parts"][obj.name]["strand_sizes"]
            ends=np.cumsum([0]+sizes)
            assert ends[-1]==len(m.vertices)
            here[obj]=(f,ends)
        for it in range(16):
            bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
            todo=[]
            for obj,(f,ends) in here.items():
                p=field(obj.evaluated_get(dg).data.vertices,"co",3).astype(float)
                hit=internal(to_tree(p*1000.,f),f)
                if not len(hit):continue
                keys=np.searchsorted(ends[1:],f[hit,0],side="right")
                hit=hit[keys[:,0]==keys[:,1]]
                if len(hit):todo.append((obj,hit,p))
            history.append({o.name:len(h) for o,h,_ in todo})
            print("JOINT_EDGES",it,history[-1],flush=True)
            if not todo:break
            here={o:here[o] for o,hit,_ in todo}
            for obj,hit,posed in todo:
                f,ends=here[obj]
                pts=field(obj.data.vertices,"co",3).astype(float)*1000.
                if it>=3:
                    fix=free_rim(posed,f,hit,reverse[obj])
                    if fix is not None:
                        vid,delta=fix
                        pts[vid]+=delta
                        obj.data.vertices.foreach_set("co",(pts*.001).astype(np.float32).ravel())
                        obj.data.update()
                        continue
                ids=np.unique(f[hit.ravel()]);rim=np.any(np.isin(f,ids),axis=1)
                indices,local=np.unique(f[rim].ravel(),return_inverse=True)
                tmp=temper(pts[indices],local.reshape(-1,3),np.zeros(rim.sum(),int),(.00060,.00085,.00033,.0011,.00035,.00175,.00053,.0021)[it%8])
                pts[ids]=tmp[np.searchsorted(indices,ids)]
                obj.data.vertices.foreach_set("co",(pts*.001).astype(np.float32).ravel());obj.data.update()
        report["rim_dressing"]=history
        return history[-1]

    def fit(s,out,within=False):
        t=time.perf_counter();data=resolve(s);units=sum([z[2] for z in data.values()],[])
        def contact(a, b):
            return a.cat != b.cat or (within and a.cat != "fringe")
        order = nesting(units, contact=contact, priority=priority)
        report={"locks":len(units),"within":within,"parts":{},"joints":{},"order":[u.label for u in order]}
        for u in units:
            u.prepared = seat(u, *SEATS.get(u.label, (CUTS, FILLETS)))
            report["joints"][u.label]={"fillet_mm":u.prepared[-2],"allowance_scale":u.prepared[-1],"offcut_ratio":getattr(u,"offcut",0.),"receives":[v.label for v in u.mate],"volume_ratio":u.done.volume()/u.mesh.volume(),"pieces":[q.volume()/u.mesh.volume() for q in u.done.decompose()]}
            assert u.done.volume()>0
        check={}; reverse={}
        for o,(e,m,locks) in data.items():
            # Materialize the smoothed cheek bed of the spring clip too. Its old
            # unsmoothed cage extends .36 mm farther than the final contact surface.
            if o.name!="gh_curls" and not any(l.mate for l in locks):continue
            solutions = [(unit, unit.prepared[:3]) for unit in locks]
            world,cut,count,sizes,reverse[o] = transfer(s.objects["RIG"], o, m, solutions)
            o["v8_mortise"] = len(locks)
            check[o]=world
            print("MORTISE",o.name,len(world),cut,count,round(time.perf_counter()-t,2),flush=True)
            report["parts"][o.name]={"cut_faces":cut,"vertices":len(world),"min_weights":count,"strand_sizes":sizes}
        dress(s,check,report,reverse)
        bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
        for o,wp in check.items():
            final=field(o.evaluated_get(dg).data.vertices,"co",3)
            err=np.linalg.norm(final-wp,axis=1)*1000
            report["parts"][o.name]["max_error_mm"]=float(err.max())
            print("REPROJECT",o.name,round(err.max(),6),flush=True)
            assert err.max()<.035,err.max()
        evidence.write_json(out / "joinery.json", report)
        print("JOINTS_DONE",time.perf_counter()-t,flush=True)
        return report
