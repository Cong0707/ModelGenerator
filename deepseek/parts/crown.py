"""偏分的头顶、枕部半束和向前翻的水滴。发区间只共享冠点，不共用一张头盔。"""
from __future__ import annotations

import numpy as np


def _unit(v):
    return v / np.maximum(1.e-10, np.linalg.norm(v, axis=-1, keepdims=True))


def _hull(points):
    """枕部留出抬发空间，左右以同一子午线出发；头箍沟随仰角前倾。"""
    d = (points - (0., .009, 1.59)) * 1000.
    radii = np.empty_like(d)
    radii[:,0] = 88. + 3.5 * np.clip((45. - d[:,2]) / 56., 0., 1.)
    radii[:,1] = np.where(d[:,1] > 0., 107., 96.)
    radii[:,2] = 113.
    q = _unit(d/radii)
    n = _unit(q/radii)
    crown = q*radii + (0., 9., 1590.)
    groove = crown[:,1] - (9. - .188 * (crown[:,2] - 1582.))
    seat = np.exp(-np.square(groove / 12.2)) * np.clip((crown[:,2]-1575.) / 23.,0.,1.)
    crown -= n * (1.85*seat)[:,None]
    return .001 * crown, n


def _radial(p):
    return _hull(p)[1]


def _conform(g, e, lift, *, start=0., stop=1., free=.13, ridge=.00041):
    """每一纵列在同一冠面上放样。顾及翻面、边缘的厚度和拐弯后的离面量。"""
    from common import groom, hairlock
    t = e.share[:-1]
    strength = hairlock.ss(start-.03,start+.04,t) * hairlock.ss(stop,stop-free,t)
    def edge(q,u):
        crest = .17+.31*np.cos(3.26*q+.47*e.index)
        return ridge*(np.exp(-((u-crest)/.29)**2)-.32*np.exp(-((u+.59)/.22)**2))
    groom.conform(g.builder,e,_hull,strength,np.interp(t,*zip(*lift)),.00016,edge,
                  from_guide=True,flatten=.1)


def _cover(g):
    """交错下层分区，正面止于额窗，背面由长发上缘接走。没有单独的封头壳。"""
    from common.hairlock import ss
    # 方位从前额向枕部增加；各片终线沿两鬓倾斜，正面不落下水平齐边。
    lanes = ((3.,62.,17.),(21.,65.,16.),(38.,77.,18.),(56.,90.,19.),
             (75.,98.,19.),(94.,105.,20.),(113.,112.,21.),(133.,116.,21.),
             (151.,117.,19.),(168.,113.,20.),(181.,115.,16.))
    for sign in (1,-1):
        for i,(angle,length,width) in enumerate(lanes):
            if i == 10 and sign < 0:
                continue
            t = np.linspace(0.,1.,17)
            a = np.radians(angle - 5.8*np.cos(3.*t+i*.35) + 2.*sign)
            v = np.radians(4.5 + t * (length - 4.5 + 2.8*np.sin(i*1.1+sign)))
            u = np.sin(v)
            p = np.column_stack((88.*u*np.sin(a),9.-u*np.cos(a)*100.,1590.+113.*np.cos(v)))
            p[:,1] -= 6.*(1.-t)**3
            h,n = _hull(p*.001)
            p = (h-n*.0068)*1000.
            w = 2.5 + (width-1.2)*np.sin(v)**.87
            w *= 1. - ss(.81,1.,t)
            e = g.lock("shell_under",sign,np.column_stack((p,w)),face=_radial,n=56,h=.21,
                       sec="wide",line=.33,span=(.02,.186),tone=.23,arch=11.2)
            _conform(g,e,((0.,-.010),(.24,-.0072),(.73,-.0066),(1.,-.008)),free=.16,ridge=.00017)


def _meeting(g):
    """顶心由后至前盖过埋根扇。沿分缝扭拢，不用单独圆盖封住冠点。"""
    for side in (1,-1):
        for k in range(4):
            m = (k+1)/4.
            q = np.array([
                (2.,44.-k*3.,1685.,2.4),(3.+m*7.,19.,1697.,6.2),
                (3.+m*9.,-2.,1702.,8.),(4.+m*13.,-15.,1700.,8.6),
                (4.+m*18.,-31.,1696.,10.),(3.+m*24.,-48.,1684.,9.),
                (2.+m*30.,-61.,1669.,7.5),(6.+m*31.,-68.,1658.,3.),
                (7.+m*32.,-71.,1652.,0.)])
            q[:,0] *= (k+.3)/3.3 if k < 3 else 1.
            q[:,2] += .56*side*np.sin(np.arange(len(q))*.72)
            e = g.lock("shell_part",side,q,n=55,sec="blade",face=_radial,h=.276,
                       arch=12.,line=.31,tone=.06+.025*k,span=(.04,.188))
            _conform(g,e,((0.,-.005),(.26,-.0019),(.54,.00155-.0004*k),
                          (.74,.00092),(.93,-.0029)),free=.25,ridge=.00035)


def _seat_pads(g,ctx):
    """把埋根束的内层锚在真实颅面，顶心只有纸厚余量，越过头皮后再鼓起。"""
    from common import hairlock, mesh_io
    from common.runtime import NATIVE
    head = next((o for o in ctx.objs if o.name == "head"),None)
    if head is None:
        if NATIVE:
            raise ValueError("实物发根缺少头骨")
        return
    shell = mesh_io.positions(head.data)
    tree = mesh_io.surface_tree(shell,mesh_io.triangles(head.data))
    origin = np.array([0.,.006,1.604])
    for strand in g.builder.bags["shell_under"].points:
        # 每列按其自身射线取到颅骨，不横向投影到最邻近的一根发束。
        ring = strand[:-1].reshape(-1,len(hairlock.SEC["wide"].x),3)
        for section in ring:
            release = hairlock.ss1(.037,.004,np.linalg.norm(section.mean(0)[:2]-origin[:2]))
            if release <= 0.:
                break
            margins = []
            for point in section:
                v = point-origin
                radius = np.linalg.norm(v)
                ray = v/radius
                hit = tree.ray_cast(origin,ray,.22)[0]
                if hit is None:
                    raise ValueError("缺少头顶支承")
                room = np.linalg.norm(np.asarray(hit)-origin)+.00082
                margins.append(radius-room)
            pull = max(0.,min(margins)) * release
            section -= pull * _unit(section-origin)
    head["root_casts"] = len(g.builder.bags["shell_under"].points)


def _pin(g):
    """将埋层绕过左右耳廓，修正被压到可见面的短梢。所有操作均在曲面真实列上。"""
    from common.hairlock import ss
    for sheet in g.builder.bags["shell_under"].points:
        x,y,z = sheet.T
        ramp = ss(.062,.081,np.abs(x))*ss(-.005,.013,y)*ss(.056,.031,y)
        ramp *= ss(1.606,1.579,z)*ss(1.522,1.543,z)
        x += np.sign(x)*ramp*.0063
    for sheet in g.builder.bags["shell_part"].points:
        x,y,z = sheet.T
        q = ss(1.682,1.657,z)*ss(-.038,-.056,y)
        y += q*.0145
    for i,sheet in enumerate(g.builder.bags["bangs_lobes"].points):
        # 根部发路逐渐偏向额心。不要在眉窗中央切出一对平直的等腰三角。
        x,y,z = sheet.T
        if i in (2,3):
            gate = ss(1.676,1.641,z)*ss(1.579,1.619,z)
            x -= np.sign(x)*gate*(.0041 if i == 2 else .0028)
            y -= gate*.0022
    for label in ("bangs_lobes","bangs_lace","bangs_drop"):
        for sheet in g.builder.bags[label].points:
            x,y,z = sheet.T
            curtain = ss(1.647,1.577,z)*ss(.067,.035,np.abs(x))
            # 避免三分之二侧脸远眼被垂直帘子扫黑；上部保留鼓起的空气层。
            y += .008*curtain*ss(-.058,-.087,y)
            x *= 1. - .076*curtain*ss(.034,.014,np.abs(x))


def _swept_back(g):
    """不是对称髻：八字中缝的外层从顶点绕过两颞，再收回白结根部。"""
    layout = (
        ((1,-19,1699,3),(1,18,1701,10),(4,53,1691,18),(7,88,1664,22),
         (9,108,1628,23),(6,115,1598,18),(4,115,1575,8),(0,110,1565,0)),
        ((6,-22,1699,3),(14,9,1700,10),(24,44,1690,15),(36,78,1660,18),
         (38,99,1623,19),(31,108,1596,16),(12,116,1573,9),(1,111,1566,0)),
        ((10,-24,1701,3),(23,2,1698,9),(40,33,1684,14),(56,58,1658,17),
         (60,76,1623,16),(50,95,1597,17),(30,111,1577,13),(8,116,1569,7),(0,109,1567,0)),
        ((7,-27,1699,3),(31,-13,1694,8),(57,15,1674,14),(73,38,1644,16),
         (78,55,1611,17),(68,79,1586,17),(48,97,1571,14),(21,111,1566,10),(3,111,1568,0)),
        ((6,-31,1699,3),(37,-23,1688,8),(65,-9,1665,14),(83,15,1627,16),
         (87,31,1598,14),(80,62,1574,16),(57,93,1558,14),(28,111,1558,8),(8,110,1565,0)),
        ((4,-29,1694,2),(43,-31,1678,10),(72,-20,1642,15),(88,-1,1608,14),
         (90,27,1573,12),(81,55,1555,14),(65,82,1540,13),(43,100,1531,7),(27,105,1523,0)),
    )
    for sign in (-1,1):
        for i,path in enumerate(layout):
            p = np.array(path,float)
            t = np.linspace(0.,1.,len(p))
            p[:,0] += sign*(1.3-2.6*t) + 1.7*np.sin(t*np.pi*(i+2))*t
            p[:,2] += sign * 2.45 * np.sin(4.*t+i*.48)
            if i == 0:
                p[:,0] *= .71
            e = g.lock("shell_wrap",sign,p,face=_radial,sec="blade",arch=10.,
                       h=.202+.011*i,n=92,tone=.068+.022*(i%3),line=.61,span=(0.,.57))
            _conform(g,e,((0.,-.005),(.22,-.0014+.00022*i),(.61,-.0008+.00064*i),
                          (.84,.001+.00064*i),(1.,.0003)),free=.115)
        for i in (1,3,5):
            p = np.array(layout[i],float)
            p[:,0] += np.linspace(.5,5.8,len(p))
            p[:,3] *= .224
            e = g.lock("shell_fly",sign,p,face=_radial,sec="leaf",arch=8.,h=.25,n=79,
                       tone=-.048,line=.41,span=(0.,.41))
            _conform(g,e,((0.,-.003),(.35,.0022),(.785,.005),(1.,.003)),free=.21,ridge=.00023)


def _temple(g):
    """主分缝到鬓片上端只作一次翻面，结束在外眼角上方，不压过眉窗。"""
    for sign in (-1,1):
        sweep = (
            ((1,-36,1692,1.7),(14,-38,1693,8),(33,-46,1681,13),(51,-51,1662,17),
             (64,-49,1636,18),(70,-46,1606,16),(69,-46,1582,12),(65,-50,1566,5),(61,-52,1557,0)),
            ((0,-32,1695,2),(19,-32,1696,7),(44,-33,1684,13),(65,-31,1660,15),
             (78,-25,1635,16),(84,-18,1603,15),(84,-16,1574,10),(79,-19,1556,4),(71,-23,1544,0)),
            ((3,-29,1696,1.5),(24,-24,1697,8),(51,-19,1682,13),(73,-12,1657,14),
             (87,-3,1621,13),(90,4,1597,13),(90,14,1566,10),(89,31,1548,6),(81,48,1533,0)),
        )
        for i,points in enumerate(sweep):
            path = np.array(points,float)
            path[:,0] += sign*np.linspace(.1,1.03,len(path))
            path[:,2] += sign*np.linspace(.39,-1.6,len(path))
            e = g.lock("shell_sides",sign,path,n=85,sec="blade",face=_radial,arch=10.,
                       h=.249,span=(0.,.53),tone=.084-.019*i,line=.78)
            _conform(g,e,((0.,-.006),(.13,-.0016),(.32,.0004),(.64,.0013),(.95,.0004)),
                     stop=.88,free=.32,ridge=.00066)
        # 太阳穴外游丝，内段嵌于大面，后梢挑离。
        g.lock("spray_temple",sign,[(45,-54,1661,.47),(62,-53,1642,1.41),(77,-43,1618,1.7),
               (89,-36,1593,1.42),(94,-32,1575,.84),(100,-25,1569,.5),(108,-25,1571,0.)],
               h=.36,n=59,sec="thin",face=_radial,line=.47,span=(.10,.57),tone=-.067)


def _brow_field(points):
    """小弧额面向左右缓转，保留侧视刘海下缘离开眼皮的空隙。"""
    w = np.clip((points[:,2]-1.602)/.093,0.,1.)
    return _unit(np.stack((points[:,0]*10.4,-1.+.49*w,1.50*w**1.58),axis=1))


def _heart(g):
    """共根分三尖的中锋：右边窄瓣回收，宽瓣略过中心再向左勾。"""
    from common import hairlock, hairsheet
    b = g.builder
    spine = .001*np.array([(1,-31,1688),(0,-48,1687),(-1,-65,1673),(-1.5,-79,1651),
                           (-.6,-87,1628),(.8,-89,1609),(1.5,-87.7,1591),(1,-84,1580),
                           (-2,-80,1572),(-7,-77,1569)],float)
    name = "droplet"
    b.chain(name,spine,8,hairlock.Swing(.244,.103,.14,.34,.0036),"parting",.54,.038)
    # 面向 -Y、向下生长，截面的负横坐标对应正面画面右侧。分开后使用各自的自由路径。
    def tip(points, height, turn, shoulder):
        return hairsheet.Branch(path=.001*np.array(points,float),hold=.74,bow=height,
               twist=((0.,0.),(.54,turn*.54),(1.,turn)), facing=_brow_field,
               w=((0.,1.),(.22,shoulder),(.50,.69),(.77,.34),(.94,.072),(1.,0.)))
    tips = (
        tip(((10.,-86.1,1582.),(8.4,-83.,1575.4),(4.5,-80.,1570.8),(-1.,-77.,1568.8)),.25,-13.,.96),
        tip(((1.,-87.,1581.2),(-2.,-84.6,1575.),(-7.1,-81.,1569.4),(-13.8,-78.7,1567.7)),.29,11.,.96),
        tip(((-8.1,-87.8,1582.),(-11.5,-86.,1577.),(-16.,-82.,1573.3),(-21.4,-78.5,1571.7)),.24,7.,.88),
    )
    fork = hairsheet.Fork((-.61,.49),tips,t=.774)
    ridges = (hairsheet.Ridge.straight(-.66,-.43,.00064,.31),
              hairsheet.Ridge.straight(.24,.18,.00069,.51),
              hairsheet.Ridge.straight(.59,.51,-.00024,.195))
    sheet = hairsheet.sheet(b,"bangs_drop",name,spine,
                ((0.,.003),(.14,.011),(.37,.0152),(.55,.0158),(.71,.0134),(.87,.0093),(1.,0.)),
                fork,ridges,(1.584,1.620),nt=19,n=119,
                bow=((0.,.0036),(.7,.003),(1.,.0006)), k=((0.,12.),(.63,9.1),(1.,6.3)),
                h=.223,twist=((0.,.02),(.40,-.041),(.79,.10),(1.,.174)),
                tone=((0.,.118),(.31,.008),(.7,-.063),(1.,-.114)),
                under=.245,valley=.11,facing=_brow_field,melt=.008)
    if not len(sheet.pair) == len(b.points(sheet.lock)):
        raise ValueError("分叉正反点配对丢失")


def _panes(g):
    # 额窗的边缘依 B01 旋正后的眉和外眼角标定。故意不镜像五瓣的尖端与翻卷。
    broad = (
        ((1,-31,1689,2),(3,-49,1686,7),(8,-65,1674,10.3),(14,-76,1654,10.8),
         (17,-81,1628,9.7),(17.5,-81.5,1604,6.7),(15,-78.3,1586,4.1),(11,-76,1576,1.9),(7,-73,1571,0)),
        ((-1,-31,1688,2),(-6,-49,1686,6.2),(-13,-64,1671,10.2),(-19,-74,1653,11.1),
         (-22,-79.3,1629,10.9),(-21,-80,1604,10.),(-16,-79.5,1586,7.3),(-10,-76.9,1576,4.),(-3,-74,1571,0)),
        ((1,-32,1690,3),(10,-45,1688,7.8),(24,-55,1675,11.8),(36,-60,1655,14.8),
         (42,-63,1633,14.9),(47,-61,1609,12.),(50.5,-59,1591,8.4),(54,-55,1583.3,4.4),(59.5,-51.4,1578,0)),
        ((0,-34,1688,2),(-13,-46,1688,8.5),(-26,-57,1675,12.8),(-39,-60,1655,14.),
         (-47,-60,1628,13.7),(-51,-58,1606,11.3),(-51.5,-56.3,1591,6.4),(-48,-55,1584,2.9),(-43,-54.7,1581,0)),
        ((-2,-32,1692,2),(-16,-40,1692,7),(-37,-51,1674,12.3),(-51,-55,1650,13.2),
         (-61,-54,1626,12.8),(-65,-51,1599,9.1),(-66,-47,1579,6.1),(-63,-46,1566,2.8),(-59,-45.5,1560,0)),
        ((2,-35,1690,1.9),(19,-44,1690,9.3),(37,-52,1676,12.6),(53,-54,1653,14.7),
         (60,-54,1630,14.),(63,-51,1606,11.5),(65,-47,1586,8.6),(64,-44,1572,3.),(60,-42,1566,0)),
    )
    for i,rows in enumerate(broad):
        centre = i < 2
        direction = 1 if i%2 == 0 else -1
        e = g.lock("bangs_lobes",1,rows,h=.247 if centre else .304,n=88,sec="blade",
                   face=_brow_field,roll=((0.,.01),(.36,-.047*direction),(.78,.14*direction),(1.,.21*direction)),
                   arch=9.6 if centre else 14.,span=(0.,.90 if centre else .62),line=.77,
                   tone=((0.,.163),(.41,.008),(.72,.015+.031*(i%3)),(1.,-.063)),melt=(0.,.0046))
        # 把前根向同一头型归拢，远离发根后让弧度完全由画稿决定。
        _conform(g,e,((0.,-.006),(.09,-.0046),(.24,-.0016),(.53,-.002)),stop=.371,free=.246)
    lace = (
        ((-3,-46,1684,.56),(-9,-72,1662,1.7),(-10,-87.6,1634,2.2),(-7,-93.,1609,1.96),
         (2,-92.,1589,1.63),(12,-88.,1579,.91),(20,-83.,1575.4,0.)),
        ((-22,-76,1632,.47),(-22,-84,1607,2.64),(-16,-85,1587,2.45),(-4,-86.1,1575,1.97),
         (6,-86.,1569.6,.85),(13,-84.9,1567.7,0)),
        ((6,-79,1659,.53),(11.5,-90.,1636,2.45),(12.3,-91.2,1604,2.46),(9,-90,1587,1.41),
         (2,-84.6,1572.4,.92),(-3.3,-81.,1568.2,0)),
        ((34,-63,1644,.32),(49,-65,1615,2.),(55,-63,1593,1.91),(52,-60,1584,1.23),(48,-58,1581.6,0)),
        ((-37,-61,1643,.44),(-46,-67,1619,1.58),(-49,-65,1596,1.31),(-47,-63,1584,.91),(-44,-60,1580.4,0)),
    )
    for i,rows in enumerate(lace):
        g.lock("bangs_lace",1,rows,sec="leaf",n=58,face=_brow_field,h=.32,
               roll=-.073 if i%2 else .108,line=.65,span=(.08,.94),tone=-.101)
    _heart(g)


def _fountain(g):
    """弦月头翘。从箍前的窄根上翻，张开宽面，尾端向内反勾。"""
    g.lock("fountain",1,[(1.,-22.,1694.,.93),(2.2,-29.,1716.,1.13),(-2.,-37.,1736.,3.56),
           (-15,-52,1747.,5.21),(-36,-68,1751.,4.97),(-61,-83,1745.,3.86),
           (-83,-94,1730.,3.63),(-94,-99,1710.4,3.96),(-94.4,-99,1698.,3.28),
           (-90.,-95.,1691.9,1.85),(-82.7,-88.,1694.,0.)],
           sec="blade",n=103,arch=22.,h=.232,span=(.02,.55),line=.94,tw_root=.04,tw_tip=.125,
           tone=((0.,.15),(.43,.001),(1.,-.029)),
           roll=((0.,-.31),(.23,-.38),(.47,.58),(.67,.90),(.85,-.36),(1.,-.92)))


def compose(g,ctx):
    _cover(g)
    _swept_back(g)
    _meeting(g)
    _temple(g)
    _panes(g)
    _fountain(g)
    _pin(g)
    _seat_pads(g,ctx)
