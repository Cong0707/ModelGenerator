"""海潮裙：腰下放量，斜裁外片、整幅条缎和两层回翻白纱共用一副裙撑。

经向 v 从腰至摆；角 a 从前中线向人物左侧。裱边、围裙、结扣和外片用同一
截面，白衬不复用外片点阵，另开有实际里外侧的压褶纸样。
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator


TAU = 2.*np.pi
WAIST = 1.088
RIBS = 24
LINKS = 11

# 高度、左右投影半径、前中深、后中深（mm）。保留腰带覆盖区及上一插值区间，
# 把放量移至胯下而非等比拓宽裙撑，横向先张开，纵深到大腿中段才舒展。
_BELL = np.array([
    (186,435,310,378), (234,441,313,375), (305,446,315,373),
    (350,443,312,369), (408,432,307,363), (465,420,302,355),
    (514,407,296,345), (572,388,285,328), (655,354,263,300),
    (747,318,228,256), (822,265,196,214), (912,193,156,164),
    (968,157,133,127), (1016,134,115,98), (1044,119,106,81),
    (1064,108,99.8,69), (1088,99.3,94.9,61.1), (1105,96,92,57),
],float)/1000.
_SECTION = PchipInterpolator(_BELL[:,0], _BELL[:,1:],axis=0)

# 顺钟形写下每一道主褶的根、腰下斜率、摆宽和深度。左右披片不取同一条镜像曲线。
# 落地褶越窄，反向回折的位置越靠近褶背。
_TUCKS = np.array([
    (-3.04,.076,.058,8.), (-2.86,-.043,.071,14.), (-2.65,.059,.104,19.),
    (-2.31,.084,.115,21.), (-2.047,-.02,.138,30.), (-1.78,-.104,.108,21.),
    (-1.48,.022,.132,29.), (-1.21,.109,.115,20.), (-.917,.041,.084,24.),
    (-.71,-.023,.068,12.), (-.524,.014,.054,8.), (-.381,.035,.071,12.),
    (-.224,-.005,.062,9.), (-.063,.012,.057,7.), (.113,.015,.079,13.),
    (.312,-.015,.074,10.), (.476,-.026,.053,7.), (.638,-.012,.065,10.),
    (.798,.052,.088,21.), (1.09,.093,.103,24.), (1.318,.031,.088,15.),
    (1.556,-.066,.127,31.), (1.91,-.113,.094,19.), (2.163,-.082,.119,27.),
    (2.387,.045,.097,22.), (2.694,-.059,.094,17.), (2.905,-.04,.066,13.),
    (3.086,-.013,.054,9.),
])


def _ss(a,b,x):
    t = np.clip((x-a)/(b-a),0.,1.)
    return t*t*(3.-2.*t)


def _unit(a):
    return a / np.maximum(1.e-12,np.linalg.norm(a,axis=-1,keepdims=True))


def _angle(a):
    return (np.asarray(a)+np.pi)%TAU - np.pi


def _axes(a):
    return np.stack((np.sin(a),-np.cos(a),np.zeros_like(a)),axis=-1)


def _window(a):
    # 开口上窄下放；缝腰过后，外片先被裙肋抬起再向前落。
    return _ss(.38,.91,np.abs(np.sin(a)))


def _tip(a):
    """条缎下缘。中前留一道宽垂弧，侧面缩进深色披片内；后中保持尾根座高。"""
    c,s = np.cos(a),np.sin(a)
    swing = .0074*np.sin(3*a+.63)+.0051*np.sin(5*a-.78)-.0045*s
    # 在两道长襞背面提起布角；只有经向受拉的位置才打断大弧。
    pinch = .010*np.exp(-((np.abs(_angle(a))-.225)/.065)**2)
    crown = .011*np.sin(7*a-.48) - .008*np.cos(11*a+.51)
    return (.318 + .010*(1.-c) + .009*(1.+c) + .163*s*s + .032*s**8
            + swing + pinch + _window(a)*crown)


def _outer_tip(a):
    # 前、后襟压着条缎，露出衬布；侧弧则由深色外片直接接到白褶。
    side = _ss(.54,.82,np.abs(np.sin(a)))
    peak = .014*np.exp(-((_angle(a-1.20))/.205)**2) - .011*np.exp(-((_angle(a+1.38))/.22)**2)
    return _tip(a) + .027 - .046*side + .004*np.cos(a*4.-.83) + peak


def _godet(a, t):
    """从两腰放到前摆的倒褶。折脊跟着布纹收进，不打断前中线的整幅缎面。"""
    side = np.sign(a)
    centre = .23 + .193*(1.-t)**2 + .021*side*np.sin(np.pi*t)
    d = (np.abs(a)-centre)/(.04+.021*(1.-t))
    return _ss(.28,.95,t)*(.010*np.exp(-((d+.95)/1.1)**2) - .019*np.exp(-((d-.33)/.76)**2))


def _fold(a,z):
    # 先在物理高度上拆出根褶、长脊和摆底三段长度，再解每一条斜褶的横向截面。
    t = np.clip((WAIST-z)/.755,0.,1.)
    hip = _ss(.0,.19,t)
    rise = _ss(.04,.88,t)**.74
    shear = _ss(.17,.9,t)
    offset = np.zeros_like(t)
    for i,(centre,slide,width,depth) in enumerate(_TUCKS):
        phi = .81*i
        lane = centre + slide*(.65*shear+.35*t) + .026*np.sin(4.35*t+phi)*np.sin(np.pi*t)
        # 支撑处收成窄而深的阴谷，进入下摆时半宽才完全展开。
        w = width*(.50+.5*hip+.08*np.sin(3*t+phi))
        d = _angle(a-lane) / w
        tilt = 1. if i%3 else -1.
        hollow = np.exp(-(d*.97)**2)
        fold = .64*np.exp(-((d-tilt*1.27)/1.13)**2) - .9*hollow
        tuck = np.exp(-((d+.41*tilt)/.59)**2) * np.exp(-((t-.089)/.092)**2)
        offset += .001*depth*((.12*hip+.82*rise)*fold-.163*tuck*_ss(.006,.051,t))
    # 根部的碎褶在重力下并入两条前襞。侧面的长脊保留，不作等距压纹。
    angle = _angle(a)
    return offset*(1.-.61*rise*_ss(.77,.92,np.cos(a))) + _godet(angle,t)


def _swag(a,z):
    """两侧以腰缝和折返点作支点，长幅垂向偏褶与两道斜向受拉折谷在这里相遇。"""
    t = np.clip((WAIST-z)/.735,0.,1.)
    s = np.sin(a)
    d = (np.cos(a)-.102+.04*s)/.86
    side = _window(a)
    centre = .586-.333*d*d+.041*s+.032*np.sin(2*a+.55)
    rise = np.exp(-((t-centre)/.078)**2) - .46*np.exp(-((t-centre-.08)/.047)**2)
    # 折返点在两侧各错开一掌。外侧长襞在转折间吊起一道偏斜的袋褶。
    angle = np.abs(_angle(a))
    axis = 1.04+.21*t+.072*s
    drag = np.exp(-((angle-axis)/.096)**2) - .56*np.exp(-((angle-axis+.132)/.067)**2)
    tuck = np.exp(-((angle-2.33+.31*t+.07*s)/.093)**2)
    return side*_ss(.106,.28,t)*(.012*rise + _ss(.29,.82,t)*(.016*drag+.013*tuck))


def _section(a,z):
    a,z = np.broadcast_arrays(np.asarray(a,float),np.asarray(z,float))
    x,front,back = np.moveaxis(_SECTION(z),-1,0)
    centre = (back-front)*.5
    r = .5*(back+front)
    volume = _fold(a,z)
    # 正面小幅帷幔：中心V形垂线在前中下挠，向侧腰汇合。
    c = np.cos(a)
    centre_dip = _ss(.83,.998,c)
    depth = (WAIST-z)/.768
    basin = depth - .126*centre_dip
    pleat = .0052*np.exp(-((basin-.075)/.031)**2)-.0039*np.exp(-((basin-.128)/.022)**2)
    volume += pleat*_ss(.64,.96,c)*_ss(.025,.12,depth)
    skirt = np.stack((x*np.sin(a),centre-r*c,z),axis=-1)
    return skirt + _axes(a)*volume[...,None]


class Bell:
    """支撑和提量只用这一份坐标。留给缝饰的 public v 是其所在布片的经纱份额。"""

    def __init__(self,ctx):
        self.ctx = ctx
        self.ribs = []
        for i in range(RIBS):
            a = -np.pi + i*TAU/RIBS
            z = np.linspace(WAIST,_tip(a)-.109,LINKS+1)
            xyz = _section(a,z)
            key = f"gown#{i:02d}"
            ctx.chain(name=key,parent="hips",pts=xyz,stiff=.167,damp=.138,grav=.73,wind=.39,
                      radius=.024,group="gown",collide=True)
            self.ribs.append(key)

    @staticmethod
    def front(v):
        t = np.asarray(v,float)
        return .513 + .046*_ss(.21,.97,t) - .034*np.sin(np.pi*t)**2

    @staticmethod
    def rear(v):
        t = np.asarray(v,float)
        return .38 - .013*t + .014*np.sin(np.pi*t)**2

    @staticmethod
    def hem(a):
        return _tip(np.asarray(a,float))

    def under(self,a,v):
        a,v = np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float))
        z = WAIST - v*(WAIST-_tip(a))
        return _section(a,z)

    def over(self,a,v):
        a,v = np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float))
        stop = _outer_tip(a)
        z = WAIST - .0025 - v*(WAIST-.0025-stop)
        # 开襟布片用同高蓝裙作底限，动态权重仍回到相同的支承行。
        gather = .0055+.010*_ss(.041,.65,v)+_swag(a,z)
        # 翘起的侧面让出一段反面：展开到圆弧上缘，在缝口处略回扣。
        curl = _window(a)*(.010*_ss(.76,.969,v) - .006*_ss(.969,1.,v))
        gap = np.maximum(.0042, gather) + curl
        return _section(a,z) + _axes(a)*gap[...,None]

    def point(self,a,v,extra=0.):
        """返回可供其他部件落位的实际外层。开口处在几毫米范围内过渡。"""
        a,v,extra=np.broadcast_arrays(np.asarray(a,float),np.asarray(v,float),np.asarray(extra,float))
        absolute = np.abs(_angle(a))
        join = _ss(-.048,.007,absolute-self.front(v))*_ss(-.034,.007,np.pi-self.rear(v)-absolute)
        inner = self.under(a,v)
        outer = self.over(a,v)
        return inner+(outer-inner)*join[...,None]+_axes(a)*extra[...,None]

    def weights_z(self,a,z):
        """左右肋与上下两节分别做平滑分配，每点最多四骨；根部第零节与髋匀接。"""
        a,z = np.broadcast_arrays(np.asarray(a,float),np.asarray(z,float))
        a,z = a.ravel(),z.ravel()
        arc = ((_angle(a)+np.pi)/TAU*RIBS)%RIBS
        index = np.floor(arc).astype(int)
        t = arc-index
        share = (WAIST-z)/(WAIST-_tip(a)+.109)
        along = np.clip(share*LINKS-.5,0.,LINKS-1.)
        k = np.floor(along).astype(int)
        f = along-k
        fixed = 1.-_ss(.003,.044,share)
        out = []
        def add(key,ids,x):
            valid = x > 1.e-9
            if valid.any():
                out.append((key,ids[valid],x[valid]))
        ids = np.arange(len(a))
        add("hips",ids,fixed)
        for shift,mix in ((0,1.-t),(1,t)):
            rib = (index+shift)%RIBS
            for i in np.unique(rib):
                part = ids[(rib==i)&(fixed<1.)]
                if not part.size:
                    continue
                w = mix[part]*(1.-fixed[part])
                for layer in np.unique(k[part]):
                    at = k[part]==layer
                    rows = part[at]
                    add(f"{self.ribs[i]}.{layer:02d}",rows,w[at]*(1.-f[rows]))
                    if layer+1 < LINKS:
                        add(f"{self.ribs[i]}.{layer+1:02d}",rows,w[at]*f[rows])
        return out

    def weights(self,a,v):
        xyz = self.point(a,v)
        return self.weights_z(a,xyz[...,2])


def _lace_material(face):
    from common import bl, toon
    label,day,shade = {
        "silk": ("underpleat", "#FFFBFE", "#E1D6E6"),
        "inside": ("pearl_reverse", "#E7DEEB", "#C8BCD2"),
        "edge": ("pressed_roll", "#FCF6FB", "#D9CCE0"),
        "blue": ("slip", "#465887", "#313B62"),
        "midnight": ("lining", "#302E52", "#22213E"),
    }[face]
    sewn = toon.toon("undertow_"+label,day,shade,threshold=.102,cast=.71,rim=.48,
                     tones=toon.Tones(half=(.18,.56),deep=(.38,(.67,.71,.87)),contact=.27,hug=.12))
    if not sewn.get("slip_material"):
        if face in ("silk", "inside", "edge"):
            # 压褶深度跟着缝份走；内纱保留珠灰，外层仅在倒卷的谷底偏紫。
            nt = bl.tree(sewn)
            b = toon.Builder(nt)
            pressure = b.n("ShaderNodeAttribute", attribute_name="flounce_press").outputs["Fac"]
            strength = b.ramp(pressure, .08, .89, 0., .79 if face == "silk" else .56)
            for key, base, deep in (("Base", day, "#CBBBD4"), ("Shade", shade, "#A999B8")):
                b.link(b.mix(strength, toon.lin(base), toon.lin(deep)), nt.nodes["TOON"].inputs[key])
        toon.finish(sewn,toon.Matter(thread=.082,pitch=.00046,grain=.012,grain_size=.00063,
                                     form=.13,soft=.04,pen=.024,occ=.26,fuzz=.019,trans=.049))
        toon.silk(sewn,broad=.058,narrow=.092,shade=.46,thread=.15,band=.041,wave=.038)
        sewn["slip_material"] = 1
    return sewn


def _face(chart, p, a, u, v, *, ring, thickness, reverse_u=False):
    """列优先的双面衣片。经向向下，外表与翻边连成封闭实壳。"""
    from common.cloth_panels import Turnover, normals
    n = normals(p,ring=ring)
    cloth = Turnover(rim=thickness*.5, feather=.00031, steps=4, allowance=.62)
    # 返还到折边里侧的 V 增量需同纸样方向；不在内外片间用重合的零面积映射。
    net = cloth.close(p,p,n,u,1.-v,thickness,face=2.,ring=ring,ends=True)
    uv = net.loops(1. if ring else 3., (1.,1.))
    uv[:,1] = 1.-uv[:,1]
    # 翻边以独立真布长展 UV；沿圆弧单调递进，而非把内外沿投回同一点。
    nc,nr = u.shape
    count = 2 * (nc if ring else nc-1) * (nr-1)
    quads = net.faces[count:]
    cells = uv.reshape(-1,4,2)[count:]
    uu = u[net.col[quads],net.row[quads]]
    vv = v[net.col[quads],net.row[quads]]
    if ring:
        uu += (uu < uu.max(axis=1,keepdims=True)-.5)
    cross = np.abs(uu[:,2]-uu[:,0]) > 1.e-8
    progress = ((np.arange(len(cells))%cloth.steps)[:,None]+[0.,1.,1.,0.])/cloth.steps
    along = .0019*(.03+.97*progress)
    uu[~cross] += np.where(uu[~cross]<.5,1.,-1.) * along[~cross]
    vv[cross] += np.where(vv[cross]<.5,1.,-1.) * along[cross]
    cells[:,:,0],cells[:,:,1] = uu,vv
    if reverse_u:
        uv[:,0] = 1.-uv[:,0]
    ang = a[net.col,net.row]
    z = p[net.col,net.row,2]
    weights = chart.weights_z(ang,z)
    return net,uv,weights


def _sew(chart,key,p,a,u,v,materials,*,ring,width,thickness,line,reverse_u=False,fluted=False,pressure=None):
    net,uv,weights = _face(chart,p,a,u,v,ring=ring,thickness=thickness,reverse_u=reverse_u)
    # 褶根不吐黑，卷边只沿衣口显墨。
    at = v[net.col,net.row]
    press = .42+.58*_ss(.01,.18,at)
    if fluted:
        press *= .69+.31*_ss(.5,1.,at)
    if len(materials)==3:
        frac = at[net.faces].mean(axis=1)
        mat = np.where((frac>.952)&(net.mat==0),2,net.mat)
    else:
        mat = net.mat
    obj = chart.ctx.mesh(key,net.points,net.faces,materials,weights,uv=uv,mat_idx=mat,
                         outline=width,line=line,thick_w=press,normals="keep",crease=0.,fine=1)
    if pressure is not None:
        from common import bl
        attr = bl.layer(bl.mesh(obj), "flounce_press", "FLOAT", "POINT")
        bl.fill(attr.data, "value", pressure[net.col,net.row].astype(np.float32))
    obj["bias_bound"] = True
    obj["dress_rib_count"] = len(chart.ribs)
    obj["course_count"] = p.shape[1]
    obj["warp_count"] = p.shape[0]
    print("COUTURE",key,len(net.points),len(net.faces),flush=True)
    return obj


def _cuts(n):
    # 头尾多排，防止熨平开口和下摆弧度。
    return np.r_[0.,.0038,.008,.015,np.linspace(.025,.971,n),.982,.991,.997,1.]


def _drape(chart):
    from . import paint_tex
    # 整幅竖条衬裙，背缝 UV 展开，前中心不跳线。
    u,v = np.meshgrid(np.arange(384)/384.,_cuts(69),indexing="ij")
    a = (u-.5)*TAU
    p = chart.under(a,v)
    _sew(chart,"dress_satin",p,a,u,v,[paint_tex.material("satin"),_lace_material("blue")],
         ring=True,width=.00183,thickness=.00139,line="#222037")
    lining = _lace_material("midnight")
    motif = paint_tex.material("brocade")
    for sign,label in ((1,"L"),(-1,"R")):
        # 左右都按环的正方向缝。反侧只颠倒印花经线的次序，不反转外法线。
        s = np.r_[0.,.002,.005,np.linspace(.010,.99,178),.995,.998,1.]
        u,v = np.meshgrid(s,_cuts(73),indexing="ij")
        f,r = chart.front(v),np.pi-chart.rear(v)
        a = f+(r-f)*u if sign>0 else -r+(r-f)*u
        p = chart.over(a,v)
        _sew(chart,"dress_brocade_"+label,p,a,u,v,[motif,lining],ring=False,
             width=.00225,thickness=.00154,line="#19172F",reverse_u=sign<0)


def _paper(number,phase):
    """打褶刀按不等长的纸样移动，弯曲角、经向长度和横移量彼此独立。"""
    from common.gathers import Gathers
    i = np.arange(number)
    ratio = np.array([.88,1.19,.87,1.08,1.14,.83,1.11,.99,.93,1.09])
    w = ratio[(i+phase)%len(ratio)]*(1.+.071*np.sin(i*.72+.83*phase))
    marks = np.r_[0., np.cumsum(w)]
    edges = -np.pi+.054*phase+TAU*marks/marks[-1]
    peaks = np.array([88.,96.,89.,78.,94.,86.,97.,81.,92.,84.,95.])[(i*3+phase)%11]
    # 向内折的一面落在大折谷后面，朝向开口的一排只翻过接近直角。
    # The underlayer turns on the smaller inside radius. Keep its lining
    # just shy of vertical as the second roll emerges past the main hem.
    if phase:
        peaks = np.minimum(peaks, 84.)
    shear = (.041 if phase else .058)*np.sin(1.84*i+.69*phase)
    return Gathers(edges,24,peaks,root=24.,power=.73,shear=shear)


def _flounce(second):
    """独立的长短纱纸样。沿共用的蓝缎包络成形，侧摆下放，正面只露一线底衬。"""
    paper = _paper(35 if second else 27,3 if second else 0)
    i = np.arange(len(paper.peaks))
    amp = paper.smooth(1.+.124*np.sin(2.16*i+.67)+.062*np.cos(.91*i))
    lace = np.array((0.,.024,.06,.113,.18,.245,.333,.426,.51,.59,.66,.72,.782,.835,
                     .883,.92,.941,.957,.971,.987,1.))
    # 花边与大褶同走经向，但每瓣三枚小扇不随着外缘折回而改变针数。
    fan = (.5-.5*np.cos(3.*TAU*paper.phase))**.72
    tension = np.sin(TAU*paper.phase)

    def section(t,a,ridge):
        hip = _window(a)
        depth = .073+.068*hip if second else .049+.041*hip
        up = .018 if second else .034
        z = _tip(a) + up - (up+depth)*t
        # 正面宽瓣下垂，翻口挂起；有厚度的双滚边开两次小波，不把大褶削成锯齿。
        turn = (.0065 if second else .0088)*amp*(1.-2.*ridge) + .0035*tension
        z += (turn+.016*(amp-1.))*_ss(.14,.98,t) - .0024*fan*_ss(.82,1.,t)
        pitch = (.017+.007*hip) if second else (.022+.008*hip)
        gap = .053 if second else .017
        fold = (ridge-.50)*amp*pitch*(.20+1.08*t**1.22)
        # 余量在越过缎边之后才展开；后层退入前层，防止谷尖在同一高度互穿。
        release = _ss(.45,.98,t)*(.018 if second else .017)
        roll = .0012*np.exp(-((t-.945)/.043)**2) - .0014*_ss(.959,1.,t)
        return z,fold - gap + release + roll

    def place(a,z,amount):
        # 白衬在缎面倒褶内侧，不把尖锐的缎面折线再次压到回卷纱上。
        # 褶座保留外峰包络，谷底内退；越过蓝边后由纱的纸样独立接管。
        t = np.clip((WAIST-z)/.755,0.,1.)
        recess = .80*_ss(.018,.085,_tip(a)-z)*_godet(_angle(a),t)
        return _section(a,z)+(amount-recess)[:,None]*_axes(a)

    pleat = paper.loft(lace,section,place)
    p = pleat.points.transpose(1,0,2)
    a = pleat.angle.T
    u,v = np.meshgrid(np.arange(len(p))/len(p),lace,indexing="ij")
    # 折根在谷里拖出逐渐消退的三角影，沿回折一侧留较短的细影。
    phase = TAU*paper.phase[:,None]
    groove = .5+.5*np.cos(phase+.33*(1.-v))
    pressure = groove**(1.2+4.8*v)*(.88-.47*v) + .21*(1.-v)**2
    pressure += .16*fan[:,None]*np.exp(-((v-.96)/.023)**2)
    return p,a,u,v,np.clip(pressure,0.,1.)


def _ruffle(chart,second):
    p,a,u,v,pressure = _flounce(second)
    face = _lace_material("inside" if second else "silk")
    _sew(chart,"flounce_depth" if second else "flounce_snow",p,a,u,v,
         [face,_lace_material("inside"),_lace_material("edge")],ring=True,
         width=.00109 if second else .00134,thickness=.00087,line="#504057",
         fluted=True,pressure=pressure)


def build(ctx):
    chart = Bell(ctx)
    _drape(chart)
    _ruffle(chart,False)
    _ruffle(chart,True)
    return chart
