"""V8 rest-fit at the small intersections under the throat and back bow."""
import numpy as np


def ramp(a,b,x):
    u=np.clip((x-a)/(b-a),0.,1.)
    return u*u*(3.-2.*u)


def _arm_tones(b):
    from common import toon
    back = b.ramp(b.sep(b.attr("rn"))[1], -.48, .36)
    return toon.lin("#FFEEE9"), b.mix(back, toon.lin("#F8D1C8"), toon.lin("#FFEBE6"))


def _wrist(parts, arm):
    """Fade the painted hand into the arm across the actual bind-space overlap."""
    from common import bl, hands_geo, mesh_io, toon
    axis = hands_geo.unit(hands_geo.EL - hands_geo.W)
    for side, sign in (("L", 1.), ("R", -1.)):
        mesh = parts["hand_" + side].data
        distance = (mesh_io.positions(mesh) * (sign, 1., 1.) - hands_geo.W) @ axis
        weight = ramp(-.045, .016, distance)
        mesh.attributes.new("wrist_blend", "FLOAT", "POINT").data.foreach_set("value", weight.astype(np.float32))
    tree = parts["hand_L"].data.materials[0].node_tree
    b = toon.Builder(tree)
    blend = b.n("ShaderNodeAttribute", attribute_name="wrist_blend").outputs["Fac"]
    hand = tree.nodes["TOON"]
    for key, colour in zip(("Base", "Shade"), _arm_tones(b), strict=True):
        socket = hand.inputs[key]
        b.link(b.mix(blend, bl.fed(socket), colour), socket)
    for key in ("CastScale", "DeepScale", "Contact"):
        target = arm.inputs[key].default_value
        socket = hand.inputs[key]
        b.link(b.ramp(blend, 0., 1., socket.default_value, target), socket)


def _skin(parts):
    # Match the warm penumbra of the portrait on exposed shoulders and limbs.
    # Split the shared material; do not recolour the face, ear or SDF layers.
    from common import toon
    prototype = parts["gem_body_upperarm_L"].data.materials[0]
    ink = prototype.copy()
    ink.name = "skin_v8_body"
    node = ink.node_tree.nodes["TOON"]
    # Use the skin normal on the bind mesh, not screen coordinates. Keep a
    # little form in the rear half-tone without a heavy burnt-orange cast.
    b = toon.Builder(ink.node_tree)
    base, tint = _arm_tones(b)
    node.inputs["Base"].default_value = base
    b.link(tint,node.inputs["Shade"])
    node.inputs["CastScale"].default_value = .36
    node.inputs["DeepScale"].default_value = .21
    node.inputs["Contact"].default_value = .23
    _wrist(parts, node)
    # Soft peach on the thighs and calves, with the warmer reflected light
    # of the illustration. Do not relight the head, hands or neck.
    legs = ink.copy()
    legs.name = "skin_v8_legs"
    bg = toon.Builder(legs.node_tree)
    dye = legs.node_tree.nodes["TOON"]
    dye.inputs["Base"].default_value = toon.lin("#FFF0E6")
    roll = bg.ramp(bg.sep(bg.attr("rn"))[1], -.48, .36)
    bg.link(bg.mix(roll, toon.lin("#FAD4C7"), toon.lin("#FFEBE4")), dye.inputs["Shade"])
    for k,o in parts.items():
        if k.startswith(("gem_body_", "sk_leg", "hand_")):
            for slot in o.material_slots:
                if slot.material==prototype: slot.material = legs if k.startswith("sk_leg") else ink


def _train(parts):
    """Face-aware opaque bluecloth and silk lining. The two sails share a loom."""
    from common import toon
    cloth = []
    for name, colors, dark in (
        ("V8_Sail_Indigo", ("#30294E", "#373061", "#46427C", "#524D87"), ("#2B2144", "#302751", "#3D376A", "#474276")),
        ("V8_Sail_Iris", ("#362756", "#483774", "#6353A3", "#A96BDF"), ("#2D204D", "#403264", "#5B489A", "#895BC4")),
    ):
        mat = toon.toon(name,colors[0],dark[0],cast=.55,rim=.25,spec=.026,
                        tones=toon.Tones(half=(.28,.58),contact=.28,deep=(.16,(.60,.52,.72))))
        tree=mat.node_tree
        b=toon.Builder(tree)
        group=tree.nodes["TOON"]
        u,v,_=b.sep(b.uv())
        # Tie iridescence to the turned hem and the cross-grain, not view angle.
        hem=b.math("ADD",v,b.math("MULTIPLY",.055,b.math("SINE",b.math("MULTIPLY_ADD",u,7.1,.43))))
        for channel,c in (("Base",colors),("Shade",dark)):
            tint=toon.color_ramp(tree,hem,list(zip((.08,.45,.78,1.),c)))
            b.link(tint, group.inputs[channel])
        cloth.append(mat)
    for name in ("sk_swallow.L","sk_swallow.R"):
        mesh=parts[name].data
        if len(mesh.polygons)!=5408 or "Champagne" not in mesh.materials[2].name:
            raise ValueError("Unexpected layers on " + name)
        mesh.materials[0]=cloth[0]; mesh.materials[1]=cloth[1]
        for face in mesh.polygons:
            layer,i=divmod(face.index,2704)
            row,col=divmod(i,52)
            edge=col in (0,27,51) or (row==48 and col<28) or (row==51 and col>=28)
            if face.material_index==2 or edge:
                face.material_index=2
            elif not layer:
                face.material_index=0
            else:
                # A wide indigo facing, then the narrower violet return.
                face.material_index=int(col>=28 or row>=49)
        mesh.update()


def fit(ctx,objects):
    parts={o.name:o for o in objects if o.type=="MESH"}
    report={}
    _skin(parts)
    _train(parts)
    for key in ("gm_top_lozenge","gm_ribbon_tail_L","gm_ribbon_tail_R","gh_face_locks","neck","sk_flounce_lace","sk_flounce_petal","sk_flounce_organza"):
        o=parts[key]
        mesh=o.data
        p=np.asarray([v.co[:] for v in mesh.vertices])*1000.
        x,y,z=p.T.copy()
        if key=="gm_top_lozenge":
            w=ramp(1393.,1407.,z)
            p[:,2]-=1.64*w
            p[:,1]+=.58*w
        elif key.startswith("gm_ribbon_tail"):
            w=ramp(1176.,1191.,z)
            p[:,0]+=np.sign(x)*4.33*w
            p[:,1]-=.24*w
            p[:,2]-=.48*w
        elif key=="neck":
            # Shoulder stance spreads the nape slightly immediately below the jaw.
            # Preserve neck waist and the collar attachment exactly.
            w=ramp(1450.,1467.,z)*ramp(1526.,1500.,z)
            p[:,0]+=x*(.063+.021*ramp(1485.,1464.,z))*w
        elif key.startswith("sk_flounce_"):
            # Fine gathered scallops lift the seam between the larger petal rolls;
            # both surfaces of each lining follow the same continuous field.
            hem,count,phase,amp={"sk_flounce_lace":(872.,20,.9,5.3),
                "sk_flounce_petal":(910.,17,-.7,6.8),
                "sk_flounce_organza":(952.,16,.4,7.2)}[key]
            a=np.arctan2(x, -y)
            w=ramp(hem+35.,hem-3.,z)*ramp(2.79,2.08,np.abs(a))
            wave=a*count+.71*np.sin(a*5+phase)+phase
            p[:,2]+=w*(amp*np.sin(wave)+1.0*np.sin(wave*2+.33)-3.8)
        else:
            w=ramp(1310.,1395.,z)*ramp(1498.,1424.,z)
            p[:,0]-=np.sign(x)*w*(18.6+1.1*ramp(82.,103.,np.abs(x)))
        mesh.vertices.foreach_set("co",(p*.001).astype(np.float32).ravel());mesh.update()
        report[key]=int((w>0).sum())
        if "rest" in mesh.attributes:
            mesh.attributes["rest"].data.foreach_set("vector",(p*.001).astype(np.float32).ravel())
        if "rn" in mesh.attributes:
            normals=np.empty(p.size,np.float32)
            mesh.vertices.foreach_get("normal",normals)
            mesh.attributes["rn"].data.foreach_set("vector",normals)
    # The top of the arm merges into the clavicle. Fade its *inner* ink
    # return where the shoulder cap beds into the torso, not the skin mesh.
    for index,skin in enumerate(ctx.mesh_w if ctx is not None else ()):
        if skin.o.name not in ("gem_body_upperarm_L","gem_body_upperarm_R"):
            continue
        points = np.array([v.co[:] for v in skin.o.data.vertices])
        inside = ramp(1.30,1.37,points[:,2])*ramp(.117,.075,np.abs(points[:,0]))
        ctx.mesh_w[index]=skin._replace(thick_w=1.-.87*inside)
    return report
