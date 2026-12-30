"""三层潮汐钟裙：在展开的腰线分配经纱，以身侧提量反算垂褶和绣边的位置。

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

# 高度、左右投影半径、前中深、后中深。用下摆到腰的连续导数控制膨松量。
_BELL = np.array([
    (186,416,305,372), (234,420,307,368), (305,424,308,365),
    (350,420,304,361), (408,410,299,354), (465,398,294,345),
    (514,384,287,335), (572,362,275,317), (655,322,251,289),
    (747,272,216,245), (822,229,185,204), (912,183,150,158),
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
    # 蓝片居中垂坠、侧高；下缘各小弧与纵褶不同相，避免木质齿圈。
    c,s = np.cos(a),np.sin(a)
    swing = .0074*np.sin(3*a+.63)+.0051*np.sin(5*a-.78)-.0045*s
    slip = .014*np.exp(-((_angle(a-1.17))/.22)**2) - .013*np.exp(-((_angle(a+1.40))/.32)**2)
    return .318 + .117*s*s + .039*s**10 + .010*(1.-c) + swing + slip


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
    return offset


def _swag(a,z):
    """两侧以腰缝和折返点作支点，长幅垂向偏褶与两道斜向受拉折谷在这里相遇。"""
    t = np.clip((WAIST-z)/.735,0.,1.)
    s = np.sin(a)
    d = (np.cos(a)-.102+.04*s)/.86
    side = _window(a)
    centre = .626-.313*d*d+.055*s+.044*np.sin(2*a+.55)
    rise = np.exp(-((t-centre)/.063)**2) - .56*np.exp(-((t-centre-.075)/.078)**2)
    lower = .771 - .22*(d+.11)**2 + .043*s
    lip = np.exp(-((t-lower)/.06)**2)
    dart = np.exp(-((_angle(np.abs(_angle(a))-.81-.35*t))/.061)**2)
    return side*_ss(.069,.26,t)*(.0095*rise+.0058*lip-.0048*dart)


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
        stop = _tip(a) + .018 + .018*_window(a) + .007*np.cos(a*4.-.83)
        z = WAIST - .0025 - v*(WAIST-.0025-stop)
        # 开襟布片用同高蓝裙作底限，动态权重仍回到相同的支承行。
        gap = .0055+.009*_ss(.041,.65,v)+_swag(a,z)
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
    from common import toon
    label,day,shade = {
        "silk": ("underpleat", "#FFF8FB", "#CEC5DF"),
        "inside": ("pearl_reverse", "#E9E2F0", "#BEB5D0"),
        "edge": ("pressed_roll", "#F7F0F7", "#D4C6E2"),
        "blue": ("slip", "#3F507D", "#282D52"),
        "midnight": ("lining", "#272740", "#171830"),
    }[face]
    sewn = toon.toon("undertow_"+label,day,shade,threshold=.102,cast=.71,rim=.48,
                     tones=toon.Tones(half=(.18,.56),deep=(.38,(.67,.71,.87)),contact=.27,hug=.12))
    if not sewn.get("slip_material"):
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


def _sew(chart,key,p,a,u,v,materials,*,ring,width,thickness,line,reverse_u=False,fluted=False):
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
    ratio = np.array([.92,1.18,.86,1.04,1.17,.89,1.08,.99,.87,1.095])
    w = ratio[(i+phase)%len(ratio)]*(1.+.055*np.sin(i*.72+.83*phase))
    marks = np.r_[0., np.cumsum(w)]
    edges = -np.pi+.065*phase+TAU*marks/marks[-1]
    peaks = np.array([85.,98.,90.,81.,95.,87.,97.,83.,91.,84.,96.])[(i*3+phase)%11]
    # 向内折的一面落在大折谷后面，朝向开口的一排只翻过接近直角。
    shear = .106*np.sin(1.84*i+.69*phase)
    return Gathers(edges,20,peaks,root=18.,power=.66,shear=shear)


def _ruffle(chart,second):
    """两层衬边分别翻折。沿蓝缎相同的角和高度求约束包络，余量越过缝口才放开。"""
    paper = _paper(41 if second else 34,3 if second else 0)
    i = np.arange(len(paper.peaks))
    amp = paper.smooth(1.+.124*np.sin(2.16*i+.67)+.062*np.cos(.91*i))
    lace = np.array((0.,.024,.06,.113,.18,.245,.333,.426,.51,.59,.66,.72,.782,.835,.883,.92,.949,.971,.987,1.))
    def section(t,a,ridge):
        # 两件不共用根圈和下缘。抬起的侧摆露出更多白褶。
        hip = _window(a)
        open_out = _ss(.09,.97,t)
        beach = _tip(a)
        depth = .108+.016*hip if second else .056+.011*hip
        up = .016 if second else .040
        z = beach+up-(up+depth)*t + (.0048*amp*(2.*ridge-1.)+.0056*(amp-1.))*open_out
        z += .0028*np.sin(3.*a+1.7*second)*t
        pitch = (.0095+.0075*hip) if second else (.014+.009*hip)
        gap = (.038 if second else .0115) + (.0015 if second else .0022)*amp
        # 棱谷朝内，外面只从衣摆以下翻出；第二层比第一层深，错开谷峰。
        fold = (ridge-.50)*amp*pitch*(.22+1.35*t**.87)
        release = _ss(.33,.96,t)*(.015 if second else .013)
        edge = .00092*np.exp(-((t-.943)/.031)**2)
        return z,fold - gap + release + edge
    def place(a,z,amount):
        return _section(a,z)+amount[:,None]*_axes(a)
    pleat = paper.loft(lace,section,place)
    p = pleat.points.transpose(1,0,2)
    a = pleat.angle.T
    u,v = np.meshgrid(np.arange(len(p))/len(p),lace,indexing="ij")
    face = _lace_material("inside" if second else "silk")
    _sew(chart,"flounce_depth" if second else "flounce_snow",p,a,u,v,
         [face,_lace_material("inside"),_lace_material("edge")],ring=True,
         width=.00109 if second else .00134,thickness=.00087,line="#504057",fluted=True)


def build(ctx):
    chart = Bell(ctx)
    _drape(chart)
    _ruffle(chart,False)
    _ruffle(chart,True)
    return chart
