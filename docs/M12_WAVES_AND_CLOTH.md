# 显式造型：发幕、衣片与表面光学

[原图量体](WORKFLOW_FOR_WEAK_LLMS.md) · [出参和复核](M10_COMPONENTS.md)。公共层不决定角色长相。装配方提供轨迹、袖段、花纹、配色和挂点；下例是一套独立练习，不是引擎默认。

## 从赤足常服起步：直发、米色短袖、酒红短褶裙

用 `python main.py new 名字` 生成独立示例包，保留原有基础常服、`BODY`、头部和发冠。别将 `everyday` 设为 `False` 来关闭短袖：礼装分支还需要有效鞋壳和 `last_fit`。示例常服在 `parameters()` 里额外登记以下配色；没有刺绣时不用声明任何绣线键。

```python
"basics": dict(top="#F6E6C7", top_shadow="#CCAC86", bottom="#6C2F43", bottom_shadow="#4C1C37"),
```

在新包入口中，给新发组登记前缀以参与体型适配。保留原有其他函数。

```python
def design():
    spec = foundation.profile(__package__, BODY)
    spec["hair_prefixes"] = ("bob_hair_",)
    return spec

def model(p):
    from .parts import linen, fall
    if p.controls.hair:
        foundation.layered_hair(p)
        p.hair(fall)
    if p.controls.outfit == "full":
        p.tailors.append(linen.tailor)
```

新增 `parts/fall.py`。下列毫米控制站和七条直导轨是这个练习的主动选择，`finish()` 不会补刘海或鬓发。

```python
def build(ctx):
    import numpy as np
    from common.wave_groom import WaveGroom, Silk
    dye = Silk(("#23494B","#37746A"),("#162F37","#26554F"),("#7AA89A","#93B6AA"),strength=.56)
    hair = WaveGroom(ctx, prefix="bob", silk=dye)
    rail = [(0,70,1610,5),(0,112,1540,19),(0,126,1480,20),(0,134,1410,22),
            (0,145,1335,22),(0,144,1305,18),(0,144,1299,0)]
    back = [(0,59,1610,39),(0,94,1540,89),(0,108,1480,104),(0,118,1420,109),
            (0,128,1340,106),(0,126,1324,94),(0,121,1319,0)]
    def straight(p,t,u):
        p[:,0] = u*np.interp(t,[0.,.25,.51,1.],[50,84,100,103])
        p[:,1] -= 36*u**2
        p[-2:,2] += 4.*u
        return p
    hair.curtain("sheet",rail,lanes=np.linspace(-1.,1.,7),section=straight,nodes=5,
                 backing=back,backing_bag="base",backing_style=dict(h=.21),h=.32)
    hair.finish()
```

新增 `parts/linen.py`。下面的袖筒只占前臂区间，只有一种颜色，图案与搭扣均不附带。

```python
def tailor(ctx):
    import numpy as np
    from common import drape, finery, textiles
    wine = textiles.material("wine_wool", "twill", "#88354A", "#521F37", reflection="F3C7A7")
    reverse = textiles.material("wine_lining", "cotton", "#572432", "#341A27")
    cream = textiles.material("oat", "cotton", "#EEDCBD", "#AA906F")
    skirt = drape.Bell(1.078,.345,.279,radii=(.133,.124,.115),fullness=.045,lift=.018,relief=.041)
    drape.sew(ctx,"box_pleats",skirt.panel(folds=20),[wine,reverse,cream],ring=True,trim=(2,.030,.009))
    finery.sleeves(ctx,"wrist",[wine],rows=np.linspace(1.38,1.86,25),ease=.006)
```

`p.detail(module)` 调用 `build(ctx)`，如有 `tailor` 会自动挂一次；上例只有后置函数才单独登记。足面先于足部，袜筒和贴体服装在脚掌、腋下、颈缝成形后剪裁。当常服有齐全的自动试裙 `flat` 尺寸时，不再叠加同位置的自制裙。

## 先写版，再细分

- [发幕](../common/wave_groom.py)：`guide(rail)` 要求至少三个不同的 XYZW 站，W 是半宽，末站为零。头骨缩放按绑定人台测取，`HeadFrame` 提供解耦的根部过渡；默认颜色取当前发型的染色输入。`curtain` 需要明确的中心线、横向位置、截面函数和连续底幕轨。`cascade(rail, side=..., layers=...)` 每层由调用方给出发袋、链名、链段数、沿弧长的变形和外观。`fan` 的分叉份额与分支方向也由调用方给。`front.lock` 做额发；`finish` 只交付已有发袋，空输入报错。`Silk` 的两段反射增益只作用于材质副本。不要把短发末环强行拉长。
- [袖筒和结](../common/finery.py)：`sleeves(ctx, prefix, [mat])` 生成无装饰素袖。纵轴站为肩 0、肘 1、腕 2。单侧用 `sleeve(ctx,name,side,mats,rows=...)`；`section(t,theta,base,sign)` 返回半径、轴向偏量、起伏，`regions(cell_t,cell_theta,sign)` 返回外、里、边材料槽。用 `puff`、`taper`、`folds` 自行分配任何段，不用默认装饰点。`mount(*cuts[side], station, angle)` 仅取位置、法向。`bow`、`tail` 默认 `trim=None`，只有给出材料槽号才镶边。尾带各站是 `(x,y,z,整宽[,扭角])`。
- [钟裙](../common/drape.py)：单位米；`Bell.from_sheet(measure(ART_FLAT, bind_height))` 用中性母版站高换算，`radii` 为半宽和前、后深，`lift` 抬侧摆，`back_lift` 调后摆。`panel(lane)`、`petticoat(tier)`、`bib` 与 `bib_trim` 是独立可选件，只有显式调用才会生成。相邻整数层同角同高设计净距至少为 `gap`；成装不是数学包络，仍需检查细分、姿势与起伏。`flounce` 折角为度，缝向和面法向不能平行。
- [织物](../common/textiles.py)：按性质选 `cotton`、`twill`（旧别名 `navy`）、`pinstripe`、`lace`、`satin`、`patent`、`gilt`、`jewel`。无染料为等 RGB 灰。通过 `material(name, kind, base, shade, reflection=...)` 明确表色、背光色和反光，贴图按需传 `image` 与 `shade_image`。专属已有材质可 `finish(mat, kind, reflection=...)`，不会反复叠同类节点。几何光照和用户输入的纹理仍可能带颜色。

## 测量与门禁

1. `tools/wardrobe_reader.py --front` 先试单人原生透明、白或浅灰底，查看量体叠图的腰口、前叠片止点、主裙末、分腿和袖圆。白底无边界、同色遮挡或低置信候选须人工复核，辅助遮罩结果不能算自动出参。
2. `tools/hair_fitter.py --style wave` 新测量默认稳健拟合。`--options` 中 `robust_fit: false` 可做旧法对照；旧配方照旧重放。`tip_turn` 范围 0–1，默认 0；仅有足够自由端时尝试回钩。`views.<方向>.reconnect` 控制断开色块重接。读折角、实际交叉、严格含接触结果和三视 IoU 四栏，不能把发片草模当成整头成品。
3. `python main.py build 包名 --expressions`；检查七张原片、23 档加首档复位、鞋袜唯一装配、头发与手袖及腰裙背带。比较固定姿态下的求值网格，还要按渲染细分检查。接缝、绑点、横切和完全包裹是不同问题。变更公共源后复建旧件，在同镜头、同姿态、同一采样数下比较像素。
