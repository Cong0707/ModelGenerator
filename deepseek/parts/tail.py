"""新月尾。共用鞍线的单张分岔闭壳，弯心放样、双叶外弧、腹侧厚度互相独立。

截面单位为毫米。只有尾柄环和双翼共同的鞍桥产生拓扑分岔；不在壳底藏第二个柄，
也不把两个挖好的背鳍插进尾端。色域沿整张皮膜传播，翼缘的浅色随实际转面改变。
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator


def _unit(p):
    return p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1.e-10)


def _smooth(lo,hi,value):
    x = np.clip((value-lo)/(hi-lo),0.,1.)
    return x*x*(3.-2.*x)


# 皮膜放样：X/Y/Z、横半径、背腹半径。首段贴近后中缝但不穿过缎面，沿腰结下缘出射。
# 先横越垂带再向下沉，让尾腹从裙侧自然转出。过弯后沿鳍颈减薄，末段与双叶共用展向。
_SADDLE = 97.
_LOFT = np.array([
    (0.,79.6,1056.8, 4.6,2.1), (0.,89.3,1055.7, 6.5,3.5),
    (0.,102.8,1048.8, 9.6,6.8), (0.,120.,1035.,15.8,11.7),
    (-1.,149.,1010.,25.8,17.3), (0.,184.,971.,41.,26.8),
    (13.,220.,924.,55.,34.), (48.,254.,870.,58.7,37.),
    (99.,281.,826.,55.5,35.3), (154.,301.5,781.,53.,36.4),
    (208.,306.,731.,50.,37.), (249.,304.,675.,47.,37.),
    (276.,308.,619.,46.,36.), (300.,313.,579.,44.,35.),
    (327.,331.,556.,41.,33.), (353.,362.,558.,38.,31.),
    (376.,397.,589.,32.,27.), (395.,425.,647.,24.,20.),
    (405.,440.,707.,18.9,16.5), (407.,441.5,725.,22.8,15.9),
    (407.,441.5,743.,36.,16.6), (407.,441.5,762.,60.,17.8),
    (407.,441.5,777.,81.,18.3), (407.,441.5,789.,_SADDLE,18.4),
])


def _bend():
    # 后中缝的皮膜略长于腰内的固定骨，起点与缎面留出收边余量。
    # 离开根部后，鳍颈、合鳍关节和皮膜共轴，二者共享同一弧长刻度。
    centre = _LOFT[:,:3].copy()
    centre[:3] = ((0.,87.7,1055.05), (0.,94.1,1052.8), (.1,103.5,1048.5))
    lengths = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(centre,axis=0),axis=1))]
    spine = CubicSpline(lengths,centre,axis=0,bc_type="natural")
    guide = CubicSpline(lengths,_LOFT[:,:3],axis=0,bc_type="natural")
    thickness = PchipInterpolator(lengths,_LOFT[:,3:],axis=0)
    # 加密颈收口、鞍面和入腰的翻边，沿脊柱弧长近似等距，而非均匀时间。
    step = np.maximum(4,np.ceil(np.diff(lengths)/6.2).astype(int))
    q = np.concatenate([np.linspace(lo,hi,n,endpoint=False)
                        for lo,hi,n in zip(lengths[:-1],lengths[1:],step,strict=True)]+[lengths[-1:]])
    p = guide(q)
    tangent = _unit(guide(q,1))
    X = np.zeros_like(tangent)
    X[0] = (1.,0.,0.)
    for i in range(1,len(p)):
        # 在相邻切平面间作最小旋转；中心线竖直时也没有欧拉翻边。
        h = tangent[i-1]+tangent[i]
        X[i] = _unit(X[i-1]-h*(np.dot(X[i-1],tangent[i])/np.dot(h,tangent[i])))
    Y = _unit(np.cross(tangent,X))
    outward = _unit(np.array([.69,.724,0.]))
    turn = np.arctan2(outward@Y[-1],outward@X[-1])
    axis = q/lengths[-1]
    bias = turn*_smooth(.19,.921,axis) + .064*np.sin(2.*np.pi*axis)**3
    axial = X*np.cos(bias[:,None]) + Y*np.sin(bias[:,None])
    dorsum = _unit(np.cross(tangent,axial))
    # 最后两站锁定展翼平面，中脊偏锋向上延成两叶之间的细凹。
    w = _smooth(.947,.995,axis)[:,None]
    axial = _unit((1.-w)*axial+w*outward)
    dorsum = _unit((1.-w)*dorsum+w*np.cross([0.,0.,1.],outward))
    r,h = thickness(q).T
    return p, axial, dorsum, r,h,axis,spine,lengths


_SIDE = 32
_BRIDGE = 8


class _Skin:
    def __init__(self):
        self.points = []
        self.faces = []
        self.loops = []
        self.strength = []
        self.share = []
        self.tint = []
        self.count = 0

    def ring(self,points,station,pigment,ink):
        n = len(points)
        self.points.append(points)
        self.strength.append(np.broadcast_to(ink,(n,)))
        self.share.append(np.broadcast_to(station,(n,)))
        self.tint.append(pigment)
        self.count += n
        return np.arange(self.count-n,self.count)

    def band(self,old,new,lo,hi,offset,scale):
        n = len(old)
        q = np.arange(n);next_q=(q+1)%n
        self.faces.extend(np.column_stack((old,old[next_q],new[next_q],new)).tolist())
        u = offset + scale * np.arange(n+1) / n
        self.loops.extend((x,y) for i in q for x,y in ((u[i],lo),(u[i+1],lo),(u[i+1],hi),(u[i],hi)))

    def close(self,border,point,share,tint,ink,start,*,root=False):
        pole = int(self.ring(point[None],share,tint[None],ink)[0])
        n = len(border)
        phase = np.arange(n)*2.*np.pi/n
        outline = np.asarray(start) + .022*np.stack((np.cos(phase),np.sin(phase)),axis=1)
        for j,k in enumerate(np.roll(np.arange(n),-1)):
            idx = [border[j],border[k],pole];uv=[outline[j],outline[k],start]
            self.faces.append(idx[::-1] if root else idx)
            self.loops.extend(uv[::-1] if root else uv)


def _shaft(net):
    p,X,Y,r,h,t,spine,lengths = _bend()
    theta = -np.pi/2 + np.pi*np.arange(2*_SIDE)/_SIDE
    s,c = np.sin(theta),np.cos(theta)
    last = None
    for j,q in enumerate(t):
        # 由不等厚的水滴截面过渡到前厚后薄的扁带；中脊两面略凹，形成叉口。
        flare = _smooth(.924,1.,q)
        pad = .094*np.exp(-((q-.334)/.214)**2)*(1.-flare)
        cross = r[j]*c*(1.+pad*s)
        valley = .72*flare*np.exp(-(c/.24)**2)
        depth = h[j]*s*(1.-valley+.038*np.sin(2*theta+.83)*np.sin(np.pi*q))
        # 厚边略向前卷。出颈时脊面变平，给内弧留出一条渐收的凹折。
        tip_raise = flare*(4.8*c*c+2.3*c)
        curve = p[j]+cross[:,None]*X[j]+depth[:,None]*Y[j]
        curve[:,2] += tip_raise
        # 柄身以宽色面承托背脊；短反光只出现在受力起伏，不画贯通的管状亮线。
        sky = .448+.184*c+.082*s+.036*np.sin(2.*theta-4.*q)-.138*valley
        flow = np.sin(theta-.36*np.sin(3.1*q+.14))
        sky -= .057*np.exp(-((flow-.23)/.157)**2-((q-.57)/.35)**2)
        turn = np.exp(-((q-.76)/.104)**2)
        stream = .23*turn*np.exp(-((c-.66-.13*np.sin(8*q))/.134)**2)
        stream += .39*np.exp(-((s-.89+.65*(q-.27))/.082)**2-((q-.27)/.057)**2)
        crest = _smooth(.87,.998,c)*(.103+.18*turn)
        pigment = np.column_stack((sky,stream,crest))
        now = net.ring(curve,q,pigment,.62+.38*_smooth(.006,.115,q)-.17*flare)
        if last is None:
            net.close(now,p[0]-_unit(p[1]-p[0])*.72,0.,pigment.mean(0),.57,(.048,.959),root=True)
        else:
            net.band(last,now,.015+t[j-1]*.612,.015+q*.612,.02,.96)
        last = now
    # 一条共同截面弦，形成从左翼到右翼折回的内弧，禁止用重复点缝出开口。
    v = np.linspace(0.,1.,_BRIDGE+1)[1:-1,None]
    join = curve[_SIDE]*(1.-v)+curve[0]*v
    join[:,2] += (2.26*np.sin(v*np.pi)[:,0])
    extra = net.ring(join,1.,pigment[_SIDE]*(1.-v)+pigment[0]*v,.46)
    for sign,half in ((1,np.r_[last[:_SIDE+1],extra]),
                      (-1,np.r_[last[_SIDE:],last[0],extra[::-1]])):
        _fluke(net,half,sign,p[-1],X[-1],Y[-1])
    return spine,lengths


def _outline(sign):
    # 离鞍高度、内弧、外弧、半厚、弦拱。外侧先张开再回勾；两叶尖只作轻微错峰。
    if sign > 0:
        return ((0,0,_SADDLE,18.4,0.), (9,1.1,107.,18.9,-.9), (22,4.1,119.8,19.2,-2.6),
                (35,10.,130.2,18.7,-3.9), (48,21.,138.,17.2,-3.6), (58,38.,142.6,15.4,-2.3),
                (69,65.,146.2,12.8,.1), (80,94.5,148.6,10.2,2.9), (91,117.,149.6,7.9,5.3),
                (101,131.,149.1,5.55,6.5), (108,138.,147.9,3.75,6.8),
                (111.4,141.5,146.6,2.35,6.7), (113.,144.3,144.3,0.,6.5))
    return ((0,0,_SADDLE,18.4,0.), (9,1.1,107.,18.8,.6), (21,3.8,118.4,19.1,1.8),
            (34,10.2,128.2,18.5,3.7), (46,21.,135.3,16.8,4.7), (56,39.,139.9,15.1,4.9),
            (66,65.,143.,12.2,4.5), (76,94.,145.,10.,2.8), (86,115.,145.8,7.6,.48),
            (96,128.,145.5,5.6,-1.4), (103,134.9,144.,3.72,-2.7),
            (106.4,138.3,142.9,2.22,-3.2), (108.,140.5,140.5,0.,-3.5))


def _fluke(net,half,sign,origin,X,Y):
    a = np.asarray(_outline(sign),float)
    loft = PchipInterpolator(a[:,0],a[:,1:])
    total = a[-1,0]
    levels = np.r_[np.linspace(0.,.22,17),np.linspace(.24,.94,36),.96,.976,.987,.995,1.]*total
    # 翼根断面与鞍面精确对应；内缘的全部细分列来自同一条鞍桥。
    points = np.concatenate(net.points)[half]
    first = points-origin
    r0, q0, z0 = first@X,first@Y,first[:,2]
    m = np.arange(len(half))
    phi = np.where(m<=_SIDE, (m/_SIDE-.5)*1.62, .81+(m-_SIDE)*(.38/_BRIDGE))*np.pi
    s,c = np.sin(phi), np.cos(phi)
    root_color = np.concatenate(net.tint)[half]
    for j,z in enumerate(levels[1:-1],1):
        v = z/total
        near,far,height,bow = loft(z)
        blend = _smooth(0.,.39,v)
        # 先从共同鞍形外缘展开，再使片面在各自外锋下收窄、提尖。
        opening = _smooth(0.,.7,v)
        x = .5*((far-near)*c+far+near)
        u = (1.-blend)*(near+(far-near)*r0*sign/_SADDLE) + blend*x
        # 圆阔的水翼截面，肉厚向内弧偏移，外锋有缓慢回拱。尖端随弦宽收束。
        d = height*s*(1.-.17*c) + bow + .19*height*(1.-c*c)
        q = (1.-blend)*q0+blend*d*sign
        zrise = z + (1.-opening)*z0
        pos = origin+sign*u[:,None]*X+q[:,None]*Y
        pos[:,2] += zrise + sign*opening*.016*u
        # 向上弯的内弧用蓝紫晕色连至鞍沟，体色横跨大面，外缘只留一道柔光。
        tone = .476+.079*sign*s-.138*c+.094*v-.09*_smooth(.72,1.,c)
        quill = c + .72 - .15*np.sin(4.16*v + .45*sign)
        crown = np.exp(-((v-.57)/.26)**2)
        gleam = .31*crown*np.exp(-(quill/.164)**2)
        gleam += .17*np.exp(-((quill-.23)/.093)**2-((v-.65)/.109)**2)
        edge = _smooth(.74,.997,-c)*(.18+.31*crown)+.066*_smooth(.67,.99,c)
        tint = np.column_stack((tone,gleam,edge))
        pigment = root_color*(1.-blend)+tint*blend
        ids = net.ring(pos,1.,pigment,.72-.18*v)
        net.band(half,ids,.651+.241*levels[j-1]/total,.651+.241*v,.024 if sign>0 else .526,.45)
        half = ids
    cap = origin+sign*(a[-1,1]*X+a[-1,4]*Y)
    cap[2] += total
    cap[2] += sign*.016*a[-1,1]
    net.close(half,cap,1.,np.array([.67,.15,.51]),.46,(.18 if sign>0 else .34,.96))


def _skin(mat,ob,pigment):
    """在共用的光学节点前叠入沿脊柱续到翼缘的三条色域。"""
    from common import bl, toon
    tree = bl.tree(mat)
    b = toon.Builder(tree)
    sea = bl.layer(bl.mesh(ob),"whale_glaze","FLOAT_VECTOR","POINT")
    bl.fill(sea.data,"vector",np.clip(pigment,0.,1.).astype(np.float32).ravel())
    vec = b.n("ShaderNodeAttribute", attribute_name="whale_glaze").outputs["Vector"]
    main,flash,lift = b.sep(vec)
    light = ((0.,"#30305C"),(.23,"#424275"),(.44,"#4C5186"),
             (.61,"#555D92"),(.84,"#626CA2"),(1.,"#6A78AC"))
    dark = ((0.,"#282748"),(.32,"#35365F"),(.54,"#3D426F"),(.74,"#465084"),(1.,"#515B8A"))
    for key,hues,blue,day in (("Base",light,"#728AC6","#97B6DE"),
                              ("Shade",dark,"#54669B","#758DBF")):
        water = toon.color_ramp(tree,main,hues)
        vein = b.mix(flash,water,toon.lin(blue))
        out = b.mix(lift,vein,toon.lin(day))
        b.link(out,tree.nodes["TOON"].inputs[key])
    toon.finish(mat,toon.Matter(occ=.16,form=.19,soft=.032,pen=.035,trans=.027))
    toon.gloss(mat,amount=.014,color="#B4BEEA",rough=.29,aniso=.21)


def geometry():
    net = _Skin()
    spine,path = _shaft(net)
    pts = np.concatenate(net.points)*.001
    u = np.concatenate(net.share)
    ink = np.concatenate(net.strength)
    pigment = np.concatenate(net.tint)
    uv = np.asarray(net.loops,float)
    if not (np.isfinite(pts).all() and len(u)==len(pts)==len(pigment)==len(ink)
            and sum(map(len,net.faces))==len(uv)):
        raise ValueError("双鳍截面或纹理列不完整")
    # 物理折点在柄的转折与尾叶下方更密；末三节与分叉共动，叶中脊不扯开。
    intervals = np.array([0.,.038,.105,.193,.282,.373,.466,.55,.63,.703,.77,.83,.88,
                          .924,.957,.981,1.])
    hinges = spine(intervals*path[-1])*.001
    return pts,net.faces,uv,ink,pigment,hinges,np.interp(u,intervals,np.linspace(0.,1.,len(intervals))),u


def _bind(ctx,hinges,local,axis):
    chain = ctx.chain("whale", "hips", hinges, stiff=.197, damp=.113, grav=.39, wind=.23,
                      radius=.022, group="swimmer", collide=True)
    skin = []
    freedom = _smooth(.013,.119,axis)
    fixed = np.flatnonzero(freedom<1.)
    skin.append(("hips",fixed,1.-freedom[fixed]))
    mass = np.zeros(len(axis))
    for key,ids,w in ctx.chain_w(chain,local):
        remain = freedom[ids]*w
        active = remain>1.e-8
        skin.append((key,ids[active],remain[active]))
        mass[ids[active]] += remain[active]
    mass += 1.-freedom
    if np.min(mass)<.999:
        raise ValueError("尾根或合鳍蒙皮有缺失")
    return [(key,ids,v/mass[ids]) for key,ids,v in skin if len(ids)]


def build(ctx,skirt):
    from common import toon
    p,faces,uv,ink,pigment,hinges,section,axis = geometry()
    seat = skirt.point(np.pi,.04)
    if abs(seat[1]-hinges[0,1])>.016 or abs(seat[2]-hinges[0,2])>.016:
        raise ValueError("尾柄失去后中缝对位，请重新量取腰褶")
    material = toon.toon("tidal_whale_cobalt","#414976","#282C51",threshold=.016,cast=.65,
                         spec=.067,spec_col="#7183B5",spec_size=.986,rim=.43,
                         tones=toon.Tones(half=(.18,.51),deep=(.37,(.70,.70,.84)),hug=.13,contact=.17))
    groups = _bind(ctx,hinges,section,axis)
    ob = ctx.mesh("whale_flukes",p,faces,material,groups,uv=uv,outline=.00205,line="#1D1E3E",
                  thick_w=ink,normals="keep",fine=1,crease=0.)
    _skin(material,ob,pigment)
    ob["fluke_seam"] = _BRIDGE
    ob["joined_peduncle"] = True
