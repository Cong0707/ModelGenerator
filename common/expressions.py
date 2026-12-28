"""One native menu drives portrait tiles, lash closures and optional 3-D motion."""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Final, NamedTuple, cast

from common import bl, face, facedraw
from common.design import value, volumetric
from common.facedraw import State, sun16
from common.bl import driver, exact, find, plug, put, setup, tree
from common.say import say

if TYPE_CHECKING:
    import bpy

NAME: Final[str] = "表情 Expressions"  # of the menu, of the object that carries it and of its tab
SHIFT: Final[str] = "OpusExpression"  # the group that picks one picture of the set
PX: Final[int] = 2048
FIRST_TILE: Final[int] = 1001
TILES_IN_A_ROW: Final[int] = 10

class Expression(NamedTuple):
    name: str
    state: State
    pose: str = ""  # stable binding key, independent of the translated menu label


DEFAULT_SMILE: bool = False


def _state(params: dict) -> State:
    """Materialise a fresh state; never expose mutable recipe values to the artist."""
    fields = dict(params)
    if isinstance(mouth := fields.get("mouth"), dict):
        fields["mouth"] = mouth.copy()
    if isinstance(reflection := fields.get("iris_reflection"), dict):
        fields["iris_reflection"] = sun16(**reflection)
    return State(**fields)


def _rest_state() -> State:
    # The painted rest mouth can differ from pose zero: geometry owns that pose.
    if DEFAULT_SMILE:
        return _state(value("expressions", "smile_rest"))
    return _state(value("expressions", "calm_rest", {}))


def configure() -> None:
    """Install the recipe’s rest expression before any portrait textures are built."""
    global DEFAULT_SMILE
    DEFAULT_SMILE = value("expressions", "default_smile")
    face.DEFAULT_STATE_FACTORY = _rest_state


def expressions() -> list[Expression]:
    """Same order for the enum, image tiles, eyelids and all physical channels."""
    rows = value("expressions", "sheet")
    menu = [Expression(label, _state(params), pose) for pose, (label, params) in rows.items()]
    if not menu or any(not e.pose or not e.name.strip() for e in menu):
        raise ValueError("需要非空表情菜单、姿态标识和显示名")
    if len({e.name for e in menu}) != len(menu):
        raise ValueError("表情菜单显示名不可重复")
    return menu


def paint(states: list[State] | None = None) -> str:
    """Bake matching colour/glow atlases with the same rest tile used by the head."""
    from common.atlas import bake

    if states is None:
        states = [e.state for e in expressions()]
    if not states:
        raise ValueError("表情图集至少需要一个姿态")
    rest = face._default_state()
    # Include the actual rest state in the atlas identity, not the displaced pose.
    return bake(face, [rest, *states[1:]], PX, FIRST_TILE, lambda: face.default_texture(state=rest),
                {"physical_mouth": volumetric()})


def _set(folder: str, kind: str, count: int, like: bpy.types.Image) -> bpy.types.Image:
    """The painted pictures as one image."""
    import bpy

    im = bpy.data.images.load(f"{folder}/{kind}.{FIRST_TILE}.png")
    im.source = "TILED"
    im.filepath = f"{folder}/{kind}.<UDIM>.png"
    for tile in range(FIRST_TILE + 1, FIRST_TILE + count):
        _ = im.tiles.new(tile_number=tile)
    im.alpha_mode = "CHANNEL_PACKED"
    if like.colorspace_settings and im.colorspace_settings:
        im.colorspace_settings.name = like.colorspace_settings.name
    im.name = f"expressions_{kind}"
    return im

def _ends(n: bpy.types.Node) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """The first input and the first output of a node."""
    return n.inputs[0], n.outputs[0]

def _trees() -> Iterator[bpy.types.NodeTree]:
    import bpy

    for m in bpy.data.materials:
        if m.node_tree:
            yield m.node_tree
    for g in bpy.data.node_groups:
        if isinstance(g, bpy.types.ShaderNodeTree):
            yield g

def _showing(im: bpy.types.Image) -> Iterator[tuple[bpy.types.NodeTree, bpy.types.ShaderNodeTexImage]]:
    """Every node that reads a picture: the face, the lashes, the hair she is seen through."""
    import bpy

    for nodes in _trees():
        for n in nodes.nodes:
            if isinstance(n, bpy.types.ShaderNodeTexImage) and n.image == im:
                yield nodes, n

def _menu(names: list[str]) -> tuple[bpy.types.Object, bl.Struct, str, int]:
    """An object with nothing but the menu -> it, the input that holds the choice, the path to it, its first number.
    Geometry nodes, because Blender does not run the scripts of a file it is given; a menu is a number to a driver."""
    import bpy

    g = bl.geometry_group(NAME)
    _ = plug(g, "Geometry", "NodeSocketGeometry")
    _ = plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    menu = exact(plug(g, NAME, "NodeSocketMenu"), bpy.types.NodeTreeInterfaceSocketMenu)
    given, out = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
    switch = exact(g.nodes.new("GeometryNodeMenuSwitch"), bpy.types.GeometryNodeMenuSwitch)
    switch.data_type = "INT"
    switch.enum_items.clear()
    for name in names:
        _ = switch.enum_items.new(name)
    # Blender greys out a menu that changes nothing
    store = setup(g.nodes.new("GeometryNodeStoreNamedAttribute"), data_type="INT")
    put(store.inputs["Name"], "expression")
    chosen, number = _ends(switch)
    _ = g.links.new(given.outputs[NAME], chosen)
    _ = g.links.new(given.outputs["Geometry"], store.inputs["Geometry"])
    _ = g.links.new(number, store.inputs["Value"])
    _ = g.links.new(store.outputs[0], out.inputs[0])

    o = bpy.data.objects.new(NAME, bpy.data.meshes.new(NAME))
    o.hide_render = True
    bl.scene().collection.objects.link(o)
    m = bl.nodes_modifier(o, g, NAME)
    choice = bl.slot(m, menu.identifier)
    bl.feed(m, menu.identifier, names[0])
    items = exact(choice.bl_rna.properties["value"], bpy.types.EnumProperty).enum_items_static_ui
    numbers = {i.identifier: i.value for i in items if i.identifier}
    first = numbers[names[0]]
    if [numbers[n] - first for n in names] != list(range(len(names))):
        raise ValueError(f"the menu is not numbered in its own order: {numbers}")
    return o, choice, choice.path_from_id("value"), first

def _follow(d: bpy.types.Driver, o: bpy.types.Object, path: str, first: int) -> None:
    """Let a driver count the choice from 0."""
    v = d.variables.new()
    v.name = "v"
    v.targets[0].id = o
    v.targets[0].data_path = path
    d.expression = f"v - {first}"

def _shift(o: bpy.types.Object, path: str, first: int) -> bpy.types.ShaderNodeTree:
    """The group that moves texture coordinates on to the picture that was chosen."""
    from common import toon

    g = bl.shader_group(SHIFT)
    _ = plug(g, "Vector", "NodeSocketVector")
    _ = plug(g, "Vector", "NodeSocketVector", "OUTPUT")
    b = toon.Builder(g)
    given, out = b.n("NodeGroupInput"), b.n("NodeGroupOutput")
    choice = b.n("ShaderNodeValue")
    _follow(driver(choice.outputs[0], "default_value"), o, path, first)
    # a single picture goes on at its border, here the next one would begin
    edge = 0.25 / PX
    kept = b.n("ShaderNodeVectorMath", operation="MINIMUM")
    b.link(b.vector_math("MAXIMUM", given.outputs[0], (edge,) * 3), kept.inputs[0])
    put(kept.inputs[1], (1 - edge,) * 3)
    place = b.n("ShaderNodeCombineXYZ")
    b.link(b.math("MODULO", choice.outputs[0], TILES_IN_A_ROW), place.inputs[0])
    b.link(b.math("FLOOR", b.math("DIVIDE", choice.outputs[0], TILES_IN_A_ROW)), place.inputs[1])
    b.link(b.vector_math("ADD", kept.outputs[0], place.outputs[0]), out.inputs[0])
    return g

def install() -> bpy.types.Object | None:
    """Put the menu into the open file: an object with a drop-down list in the modifier tab, which chooses the picture
    of the face and the closure of her lids, and a tab of its own with the face close up. Runs without scripts."""
    from common import lashes
    from common.posekeys_v8 import follow

    import bpy

    offered = expressions()
    current = bpy.data.objects.get(NAME)
    if volumetric() and current and current.get("v8_expression_count") == len(offered):
        return current
    release()
    m = find(bpy.data.materials, "face")
    if m is None:  # built without the head
        return None
    states = [e.state for e in offered]
    folder = paint(states)
    o, _choice, path, first = _menu([e.name for e in offered])
    group = _shift(o, path, first)
    for kind, node in (("face", "FACE"), ("glow", "GLOW")):
        calm = exact(exact(tree(m).nodes[node], bpy.types.ShaderNodeTexImage).image, bpy.types.Image)
        every = _set(folder, kind, len(states), calm)
        o[kind] = calm  # release() gives it back
        for nodes, n in list(_showing(calm)):
            n.image = every
            step = setup(nodes.nodes.new("ShaderNodeGroup"), node_tree=group)
            step.name = f"{SHIFT}_{n.name}"
            looked_up, _colour = _ends(n)
            _ = nodes.links.new(bl.fed(looked_up), step.inputs[0])
            _ = nodes.links.new(step.outputs[0], looked_up)
    closures = [facedraw.lids(s) for s in states]
    for side in (0, 1):
        values = [pair[side] for pair in closures]
        for lash in lashes.objects(side):
            follow(lash, '["lid"]', values, o, path, first)
    if volumetric():
        from common import face_v8

        face_v8.bind_expression_menu(o, path, first, offered)
    _tab(o)
    say("EXPRESSIONS", len(states), folder)
    return o

def release() -> None:
    """Take the menu out again and give back the face as it was built: a shot plays its own. Does nothing where there
    is no menu."""
    from common import lashes

    import bpy

    for o in [o for o in bpy.data.objects if o.name.split(".")[0] == NAME]:
        for kind in ("face", "glow"):
            calm = exact(cast(bl.Struct, o[kind]), bpy.types.Image)
            for nodes in _trees():
                for n in list(nodes.nodes):
                    if not isinstance(n, bpy.types.ShaderNodeTexImage) or n.image is None:
                        continue
                    if n.image.name.split(".")[0] == f"expressions_{kind}":
                        looked_up, _colour = _ends(n)
                        step = bl.node_of(bl.fed(looked_up))
                        n.image = calm
                        _ = nodes.links.new(bl.fed(step.inputs[0]), looked_up)
                        nodes.nodes.remove(step)
        for lash in lashes.objects(0) + lashes.objects(1):
            _ = lash.driver_remove('["lid"]')
            lash["lid"] = 0.0
            lash.update_tag()
        bpy.data.objects.remove(o)
    for g in [g for g in bpy.data.node_groups if g.name.split(".")[0] in (NAME, SHIFT)]:
        bpy.data.node_groups.remove(g)
    for im in [im for im in bpy.data.images if im.name.startswith("expressions_")]:
        bpy.data.images.remove(im)

def _tab(o: bpy.types.Object) -> None:
    """A workspace for looking at her expressions: a copy of Layout, with the menu ready beside the view."""
    import bpy

    layer = bpy.context.view_layer
    manager = bpy.context.window_manager
    layout = find(bpy.data.workspaces, "Layout")
    if layer is None or manager is None or not manager.windows or layout is None:
        return
    for other in layer.objects:
        other.select_set(False)
    o.select_set(True)
    layer.objects.active = o
    if find(bpy.data.workspaces, NAME):
        return
    window = manager.windows[0]
    before = {w.name for w in bpy.data.workspaces}
    was = window.workspace
    window.workspace = layout
    with bl.standing_in(window, layout):
        _ = bpy.ops.workspace.duplicate()
    tab = next(w for w in bpy.data.workspaces if w.name not in before)
    tab.name = tab.screens[0].name = NAME
    window.workspace = was
