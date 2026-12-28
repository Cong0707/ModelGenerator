"""One production pipeline. A recipe may add its clothing and styling, never a second rig."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from . import design, foundation, host
from .evidence import write_json
from .execution import trace_build


def painters():
    from . import facedraw
    facedraw.configure()
    from . import expressions, face
    expressions.configure()
    return face,expressions


class Assembly:
    def __init__(self, out: Path):
        from .rig import Ctx
        self.ctx = Ctx()
        self.controls = design.current()["controls"]
        self.out = out
        self.steps = []
        self.done = set()
        self.tailors = []

    def run(self, fn, *args, **kwargs):
        ctx = self.ctx
        start = perf_counter()
        count = len(ctx.objs)
        print("START",fn.__module__,fn.__qualname__,flush=True)
        result = fn(*args,**kwargs)
        row = dict(module=fn.__module__,function=fn.__qualname__,objects_before=count,
                   objects_after=len(ctx.objs),chains=len(ctx.chains),bones=len(ctx.bones),
                   seconds=round(perf_counter()-start,3))
        self.steps.append(row)
        print("STEP",row,flush=True)
        return result

    def add(self, part):
        key=part.__name__
        if key in self.done:
            raise ValueError(f"重复装配 {key}")
        self.run(part.build,self.ctx)
        self.done.add(key)

    def layer(self, kind, op, *args):
        """Record actual mesh ownership at the point of creation; no name guessing on reopen."""
        start = len(self.ctx.objs)
        result = op(*args)
        for obj in self.ctx.objs[start:]:
            obj["garment_layer"] = kind
        return result

    def hair(self, module):
        self.layer("hair", self.add, module)

    def detail(self, module):
        self.layer("outer", self.add, module)
        if hasattr(module, "tailor"):
            self.tailors.append(module.tailor)

    def people(self):
        from . import head, hands, body
        for module in (head, hands, body):
            self.layer("body", self.add, module)

    def shape(self, module, rest):
        if module.__name__ in self.done:
            raise ValueError(f"重复修形 {module.__name__}")
        self.adjust(module, rest)
        self.done.add(module.__name__)

    def neck(self, rest):
        from . import neck_v8
        self.run(neck_v8.fit, rest)
        self.done.add(neck_v8.__name__)

    def adjust(self, module, rest):
        return self.run(module.fit,self.ctx,rest)

    def refine_wrists(self,rest):
        from . import hands_v8
        def finish_hands(rig):
            rig["pose_mode"]="standard"
            self.run(hands_v8.fit,None,rest)
        self.ctx.after.append(finish_hands)


def assemble(spec, recipe, name: str, pose: str, out: Path, *, matrix=False, head_review=False):
    import bpy
    with trace_build(name,out,"native"):
        _, ex = painters()
        p = Assembly(out)
        if hasattr(recipe,"prepare"):
            recipe.prepare(bpy.context.scene)
        params = spec["controls"]
        fitting_room = params.outfit == "underwear"
        p.people()
        recipe.model(p)
        foundation.complete(p)
        rig = p.run(p.ctx.finish)
        if not fitting_room and hasattr(recipe,"before_expression"):
            recipe.before_expression(p,rig)
        menu = p.run(ex.install)
        labels = [e.name for e in ex.expressions()]
        if not menu or len(set(labels))!=23:
            raise RuntimeError("原生菜单不完整")
        if fitting_room:
            foundation.present(p, rig, menu, pose)
        else:
            recipe.present(p, rig, menu, pose)
        from . import wardrobe
        from .fitting import Fitting
        layers = p.run(wardrobe.organize, bpy.context.scene, rig, params)
        session = Fitting(spec, rig, p.ctx, matrix=bool(matrix or head_review))
        measurement = p.run(session.apply, params)
        spec["camera"] = session.camera
        spec["head"]["center"] = session.camera["portrait"]
        write_json(out / "assembly.json", dict(steps=p.steps, portrait=spec["portrait"], pose=pose,
                   controls=asdict(params), layers=layers, camera=spec["camera"], measurement=measurement))
        host.finalize(spec,name,pose,rig,menu,ex.NAME,"OpusPush",labels,out)
        if head_review:
            from .photography import neck_stress
            neck_stress(bpy.context.scene, out / "neck_frames", session)
        if matrix:
            from .photography import matrix_shots
            matrix_shots(bpy.context.scene, out / "matrix_frames", session, params, matrix)
