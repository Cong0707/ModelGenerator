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


def _axis():
    # X/Y/Z、横半径、背腹半径。接根段向后展开，收腰处曲率比尾鳍展翼更早反向。
    return np.asarray([
        (0.,87.7,1055.05, 4.6,2.1), (0.,94.1,1052.8, 6.3,3.0),
        (.1,103.5,1048.5,9.4,5.6), (.6,119.,1037.,15.7,11.8),
        (1.,150.,1011.,27.,18.4), (1.,183.,969.,40.,26.2),
        (-1.,218.,916.,51.3,32.7), (3.,254.,853.,56.9,39.),
        (22.,293.,785.,57.,39.2), (68.,332.,714.,51.4,36.8),
        (130.,360.,650.,44.6,32.7), (198.,378.,601.,38.2,29.3),
        (269.,401.,566.,32.9,25.2), (327.,437.,557.,28.6,22.7),
        (380.,481.,576.,25.2,20.0), (421.,514.,616.,22.8,17.3),
        (445.,528.,666.,18.4,15.2), (450.,529.,705.,17.35,14.1),
        (451.,530.,725.,25.,12.5), (451.,530.,742.,47.6,12.),
        (451.,530.,759.,76.,12.45), (451.,530.,770.,97.,12.2),
        (451.,530.,777.,109.,11.8),
    ])


def _bend():
    lines = _axis()
    lengths = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(lines[:,:3],axis=0),axis=1))]
    spine = CubicSpline(lengths,lines[:,:3],axis=0,bc_type="natural")
    thickness = PchipInterpolator(lengths,lines[:,3:],axis=0)
    # 加密颈收口、鞍面和入腰的翻边，沿脊柱弧长近似等距，而非均匀时间。
    step = np.maximum(4,np.ceil(np.diff(lengths)/6.2).astype(int))
    q = np.concatenate([np.linspace(lo,hi,n,endpoint=False)
                        for lo,hi,n in zip(lengths[:-1],lengths[1:],step,strict=True)]+[lengths[-1:]])
    p = spine(q)
    tangent = _unit(spine(q,1))
    X = np.zeros_like(tangent)
    X[0] = (1.,0.,0.)
    for i in range(1,len(p)):
        # 在相邻切平面间作最小旋转；中心线竖直时也没有欧拉翻边。
        h = tangent[i-1]+tangent[i]
        X[i] = _unit(X[i-1]-h*(np.dot(X[i-1],tangent[i])/np.dot(h,tangent[i])))
    Y = _unit(np.cross(tangent,X))
    outward = _unit(np.array([.764,.645,0.]))
    turn = np.arctan2(outward@Y[-1],outward@X[-1])
    axis = q/lengths[-1]
    bias = turn*_smooth(.181,.941,axis) + .102*np.sin(2.*np.pi*axis)**3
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
        flare = _smooth(.936,1.,q)
        pad = .064*np.exp(-((q-.273)/.177)**2)
        cross = r[j]*c*(1.+pad*s)
        valley = .68*flare*np.exp(-(c/.23)**2)
        depth = h[j]*s*(1.-valley+.048*np.sin(2*theta+.83)*np.sin(np.pi*q))
        tip_raise = flare*(5.2*c*c+6.5*c)
        curve = p[j]+cross[:,None]*X[j]+depth[:,None]*Y[j]
        curve[:,2] += tip_raise
        sky = .421+.235*c+.07*s+.026*np.sin(theta*3.-q*4.)-.127*valley
        # 收腰内侧的两道微脊延续到鳍面；以弧长而不是世界轴绘制。
        flow = np.sin(theta-.43*np.sin(2.8*q+.14))
        vein = np.exp(-((flow-.27)/.083)**2) * np.exp(-((q-.59)/.34)**2)
        sky -= .066*vein
        light = np.exp(-((c-.7-.11*np.sin(8*q))/.064)**2)
        stream = light*(.13+.31*np.exp(-((q-.31)/.081)**2)+.32*np.exp(-((q-.735)/.062)**2))
        crest = _smooth(.896,.991,c)*(.12+.54*np.exp(-((q-.72)/.106)**2))
        star = np.exp(-((s-.91+.41*(q-.32))/.075)**2-((q-.27)/.043)**2)
        shard = np.exp(-((c-.58-.31*(q-.72))/.051)**2-((q-.72)/.057)**2)
        stream += .39*star+.42*shard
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
    # 高度、近缘、远缘、翼身半厚、纵向拱度。前后边错开，两个尖端呈收勾而非直线剪切。
    if sign > 0:
        return ((0,0,109,11.8,0.),(8,2.,120,11.8,-1.),(19,7.3,133,11.7,-2.1),
                (34,18,148,10.4,-2.9),(48,35,160,9.1,-.8),(62,59,169,7.82,1.3),
                (75,91,176,6.45,4.),(86,122,181.5,5.19,6.),(96,145,185.,4.2,8.2),
                (107,163,187.4,3.41,9.1),(120,177.2,188.2,2.28,8.1),(126,182.2,187.2,1.4,7.9),
                (128.4,185.,185.,0.,7.6))
    return ((0,0,109,11.8,0.),(9,1.8,120.6,11.8,.44),(21,7.3,131.8,11.7,1.85),
            (35,19.6,142.,10.35,3.6),(45,36.8,148.7,9.1,4.7),(56,63.3,155.,7.66,5.2),
            (67,92,159.6,6.58,4.9),(79,116.6,162.2,5.63,3.1),(90,136.1,163.3,4.1,.84),
            (98,147,163.5,3.1,-.7),(105,155.4,162.9,1.89,-1.4),(107.8,159.,161.8,1.23,-2.),
            (109.2,160.4,160.4,0.,-2.6))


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
        u = (1.-blend)*(near+(far-near)*r0*sign/109.) + blend*x
        d = height*s*(1.-.16*c)+bow
        q = (1.-blend)*q0+blend*d*sign
        zrise = z + (1.-opening)*z0
        pos = origin+sign*u[:,None]*X+q[:,None]*Y
        pos[:,2] += zrise + sign*opening*.084*u
        tone = .44+.09*sign*s+.18*c+.19*(1.-v)-.052*np.sin(5.*c+v*4.)
        gleam = np.exp(-((c+.70-.1*np.sin(v*9.))/.132)**2)*(.14+.46*np.exp(-((v-.48)/.13)**2))
        edge = _smooth(.72,.975,-c)*.76+.11*_smooth(.58,.99,c)
        # 细碎的月牙高光从前缘略向内攀，在帽尖之前退掉。
        plane = _smooth(.05,.43,v)*(1.-_smooth(.75,1.,v))
        quill = c + .68 - .17*np.sin(4.16*v + .45*sign)
        flare = np.exp(-((v-.53)/.146)**2)
        gleam += .52*flare*np.exp(-(quill/.103)**2)
        gleam += .38*np.exp(-((quill-.19)/.050)**2-((v-.58)/.065)**2)
        tone += plane*(.076*np.sin(7.42*quill+.28)-.083*np.exp(-((c-.41*v)/.196)**2))
        edge *= 1.+.115*np.sin(9.*v+.37*sign)
        tint = np.column_stack((tone,gleam,edge))
        pigment = root_color*(1.-blend)+tint*blend
        ids = net.ring(pos,1.,pigment,.72-.18*v)
        net.band(half,ids,.651+.241*levels[j-1]/total,.651+.241*v,.024 if sign>0 else .526,.45)
        half = ids
    cap = origin+sign*(a[-1,1]*X+a[-1,4]*Y)
    cap[2] += total
    cap[2] += sign*.084*a[-1,1]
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
    light = ((0.,"#2E315A"),(.23,"#393F6D"),(.44,"#444F85"),
             (.61,"#4B5686"),(.84,"#535F90"),(1.,"#626FA0"))
    dark = ((0.,"#222340"),(.32,"#2F3459"),(.54,"#343A67"),(.74,"#3D487A"),(1.,"#495483"))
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
