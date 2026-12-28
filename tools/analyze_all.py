"""Make a reference desk and a plain-language work order from actual drawings and optional measurements.
This file has no project imports. Reports are optional, explicitly supplied input, not subprocesses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage as ndi


def image(path):
    with Image.open(path) as src:
        rgb=ImageOps.exif_transpose(src).convert("RGBA")
        paper=Image.new("RGBA",rgb.size,"white")
        paper.alpha_composite(rgb)
        return paper.convert("RGB")


def regions(rgb,expected):
    """Measure content extents and split at gaps in the column support, not into equal thirds."""
    colors=np.asarray(rgb,dtype=np.int16)
    h,w=colors.shape[:2]
    edge=np.vstack((colors[0],colors[-1],colors[:,0],colors[:,-1]))
    bg=np.median(edge,axis=0)
    contrast=np.max(np.abs(colors-bg),axis=2)
    noise=np.median(np.max(np.abs(edge-bg),axis=1))
    labels,_=ndi.label(contrast>max(18.,4*noise),structure=np.ones((3,3),int))
    sizes=np.bincount(labels.ravel())
    supported=[]
    for i,box in enumerate(ndi.find_objects(labels),1):
        if box is None:
            continue
        row,col=box
        bw,bh=col.stop-col.start,row.stop-row.start
        if bh>.27*h and bw>=6 and sizes[i]>.055*bw*bh:
            supported.append(([col.start,row.start,col.stop,row.stop],int(sizes[i])))
    if supported:
        floor=max(count for _,count in supported)*.2
        supported=sorted(pair for pair in supported if pair[1]>=floor)
    if len(supported)!=expected or any(a[0][2]>b[0][0] for a,b in zip(supported,supported[1:])):
        return [],"横向主体个数不符或互相重叠。请人工分图，不做等分填补。"
    return [box for box,_ in supported],None


def palette(im):
    small=im.copy(); small.thumbnail((320,480))
    a=np.array(small)
    colors=a[np.ptp(a,axis=-1)>18]
    if not len(colors):
        return []
    quant=Image.fromarray(colors[None,:,:]).quantize(colors=8)
    rgb=quant.getpalette()
    return ["#%02X%02X%02X" % tuple(rgb[i*3:i*3+3]) for _,i in sorted(quant.getcolors(),reverse=True)]


def font(size):
    try:
        return ImageFont.truetype("msyh.ttc",size)
    except OSError:
        return ImageFont.load_default(size=size)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet",required=True,type=Path)
    parser.add_argument("--height",type=float,help="外形总高的假设标尺，米")
    parser.add_argument("--avatar",type=Path)
    parser.add_argument("--measurement",type=Path,action="append",default=[],help="附加人工选择的图像分析 JSON")
    parser.add_argument("--order",default="front,side,back")
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    order=a.order.split(",")
    if a.height is not None and not (0<a.height<100):parser.error("标尺须为正的米制数值")
    sheet=image(a.sheet)
    boxes,note=regions(sheet,len(order))
    report=dict(input_size=sheet.size,box_convention="half_open",views={},warning=note,swatches=palette(sheet))
    board=Image.new("RGB",(1800,1240),(240,242,246));draw=ImageDraw.Draw(board)
    draw.rectangle((0,0,1800,88),fill=(19,32,48))
    draw.text((30,18),"图源工作台  /  REFERENCE DESK",fill="white",font=font(36))
    words=["立绘制作 · 原图坐标与用料工单","原图左上角为原点，边框为左闭右开；中心线为外包络中线，不是骨骼轴。"]
    if note:words.append(note)
    for i,(name,b) in enumerate(zip(order,boxes)):
        x,y,X,Y=b; extent=Y-y; scale=None if a.height is None else a.height*1000/extent
        report["views"][name]=dict(box=b,extent_px=extent,mm_per_px_if_full_height=scale)
        words.append(f"{name}：原图框 {b}，高 {extent}px。"+(f"按外形标尺约 {scale:.4f} mm/px。" if scale else "未设标尺。"))
        draw_src=ImageDraw.Draw(sheet)
        draw_src.rectangle((x,y,X-1,Y-1),outline=(6,142,139),width=4)
        draw_src.line(((x+X)/2,y,(x+X)/2,Y),fill=(226,80,67),width=2)
        draw_src.text((x+6,y+5),f"{name}  {extent}px",font=font(28),fill=(9,87,110))
    sheet.thumbnail((1296,1090),Image.Resampling.LANCZOS)
    board.paste(sheet,(15+(1296-sheet.width)//2,101+(1090-sheet.height)//2))
    if a.avatar:
        portrait=image(a.avatar)
        report["portrait_size"]=portrait.size
        portrait.thumbnail((442,560),Image.Resampling.LANCZOS)
        board.paste(portrait,(1330,110))
    draw.text((1330,704),"有彩色样 / 非材质真值",font=font(24),fill=(41,53,70))
    for i,color in enumerate(report["swatches"]):
        x=1330+220*(i%2);y=756+74*(i//2)
        draw.rectangle((x,y,x+66,y+49),fill=color)
        draw.text((x+72,y+9),color,font=font(23),fill=(41,53,70))
    words+= ["画面有彩色组："+" / ".join(report["swatches"]),"先校准遮挡和机位，再定头身与发型。不要用连通域直接推算裸身或不可见侧。"]
    report["measurements"]=[]
    for src in a.measurement:
        obj=json.loads(src.read_text(encoding="utf-8-sig"))
        report["measurements"].append(dict(name=src.name,data=obj))
        words.append("\n附表："+src.name)
        for key,val in obj.items():
            if isinstance(val,(int,float,str)) or val is None:
                words.append(f"  {key}：{val}")
    a.out.mkdir(parents=True,exist_ok=True)
    board.save(a.out/"reference_desk.png")
    (a.out/"reference_desk.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    (a.out/"MODELING_BRIEF.md").write_text("\n".join(words)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
