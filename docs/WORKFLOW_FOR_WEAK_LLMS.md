# 从原图到施工工单：不靠目测猜数据

## 1. 先区分测量和假设

只将同人设、同方向、同姿态、同标尺的参考做几何对比。原像素使用左上原点；矩形半开；区分画面左右与人物左右。角色的侧面朝画面左为默认。`null`、`incomplete`、`inferred` 不是零。三视自动分割失败先裁切再标锚点，不要把裁掉的鞋底、发梢或发际线补成观测。

## 2. 直接运行独立工具

以下输入文件名仅为占位，角色包不附建模输入图片。请换成有权使用的本地原图；每个工具可独立使用。`analyze_all.py` 独立读取原画生成分栏、色样与坐标工单，`--measurement` 可多次显式附加所需的测量报告，不会调用其它脚本。

先读[立绘转纸样和候选复核](M10_COMPONENTS.md)。工具不调用工程入口，也不能直接由一张图推出深度或固有色。

```text
python tools/wardrobe_reader.py --front FRONT.png --out .build/analysis/outfit
python tools/wardrobe_reader.py --front KIT.png --kit --out .build/analysis/kit
python tools/source_coverage.py --root . --sample 名字=.build/analysis/outfit/plate.md --out .build/analysis/coverage
python tools/analyze_all.py --sheet SHEET.png --avatar AVATAR.png --height 1.76 --out .build/analysis/desk
python tools/body_analyzer.py --sheet SHEET.png --height 1.70 --out .build/analysis/body/sheet
python tools/voxel_hull.py --sheet SHEET.png --height 1.70 --res 120 --order front,side,back --side-facing left --out .build/analysis/voxel/real --strict
python tools/face_analyzer.py --avatar FACE.png --side-img SIDE.jpg --out .build/analysis/profile/claude
python tools/eye_analyzer.py --avatar AVATAR.png --reference-left 132 248 212 312 --reference-right 236 248 316 312 --out .build/analysis/eyes/a
python tools/hair_fitter.py --sheet SHEET.png --style wave --height 1.76 --seed 42 --strands 80 --out .build/analysis/manual --strict
python tools/hair_fitter.py --replay .build/analysis/manual/hair_fit.json --out .build/analysis/rebuilt --strict
python tools/visual_diff.py --ref REF.png --swatches 6 --out .build/analysis/palette
python tools/visual_diff.py --ref REF.png --render TEST.png --mode face --zones zones.json --out .build/analysis/check
python tools/purity_audit.py --root . --out .build/analysis/clean
```

- **身体**：先读 `body_spec.json` 的分轨依据与置信度。支持 `--front-mask`、`--side-mask`、`--back-mask`，以及排除掩码。用连续多行确认同一侧大腿前后缘、膝部折角和髋膝踝轴线；仅露肤部分不能外推全腿厚度。轮廓丰满程度不是体脂或医学诊断。
- **体素**：`voxel_hull.json` 与 `voxel_blockout.obj` 来自正/侧/背严格交集、符号距离和等值面。优先看朝向、连通分量、开边、回投差。`--constraints` 是另加假设，需和无约束版同时留存。
- **脸**：`face_spec.json` → `profile.fit` 提供原始轮廓、单调分段插值与误差。检查鼻尖→人中→唇→颏的水平回收，不允许用单直线代替。眉线、鼻底都是代理，必要时传 `--hairline-y`、`--brow-y`、`--nose-base-y`；没有证据不填写上庭。
- **眼**：`eye_spec.json` 内单独检查每只眼的上下眼睑、虹膜拟合弧和被遮挡区域。亮白定义为三个通道最小值 ≥220 且跨度 ≤15；按原画半开窗、眼裂内部、眼神光三套口径分别记录，不可互换。
- **单图色卡**：用 `--swatches 1..16` 代替 `--render`。可加 `--crop` 或沿用 `--zones` 单独圈袖、裙、滚边和金属；未测到前景的区域不补色。`swatches.md` 记录每组前景权重和亮度 12% / 均色 / 88% 对应的图像色，不反推固有色或粗糙度。先在真实原图中确认色区，再填写相应 `ART_*` 中的颜料。
- **像素差**：原画和对照须同尺寸。`--crop x0 y0 x1 y1` 仅裁原画；`--resize-render` 是显式非原生比较。示例区域：`{"zones":{"左眼":{"box":[132,248,212,312]},"缺测":null}}`。在三倍热图定位高差边，按工单排序先修锚点再修色。

## 3. 发片控制

需要的是可驱动整头而不是测量草模时，使用[分层卷发与服饰上手例](M12_WAVES_AND_CLOTH.md)，不要拉长短发模板或直接搬入拟合网格。

`straight / layered / wave / curl / high_twins / low_twins / ponytail` 共用发冠、弧长框架和分支代码。先按 `--sheet` 拆图，也可以传 `--back-img`、`--side-img`、`--front-img`、`--top-img`。用 `--options` 读一个 JSON 对象；[十组样例](hair_cases.md) 每节的代码块即单组完整选项；另存到本地构建目录后传给工具，不要把整篇文档当作参数。

1. 在 `views.<视角>` 设 `cx`（像素中轴）、`cy`（Z=0 的像素行，顶视为 Y=0）、`scale`（px/m）、`mirror`、`framing`（body/portrait）、`seed_points`、`include` / `exclude` 像素多边形。发冠严重被挡时补 `crown_y`、`head_radius_px` 和实际可见范围。
2. `skull`、`obstacles` 分别是一个/多个 `[cx,cy,cz,rx,ry,rz]` 米制椭球。后者实际移动发面；`occluders` 仅遮挡投影，不作为避让证明。`tie_direction` 控制偏扎，`wind=[起始高度,转弯长度,下落率,后扫率]` 拟合侧风，`hem_z` 约束发梢，`relax=0..1` 调节可见截面配准。
3. `hair_fit.json` 保留色彩/方向证据、分割游程、相机与可再生参数、分片树、轨道列和指纹。`hair_fitted_preview.obj` 保留真实四边网格和 UV。`parent_column` 表示父片末排对应子片首排的起列。`--replay` 不需要图片；不带底图时只复核网格，不复造原图评分。
4. `hair_<方向>.png` 是对照板，`*_overlay.png` 是不更改网格的红线叠图，`*_edges.png` 是原始像素二值边界，`*_ids.png` 为可见片序号（从1起，0是背景或遮挡）。未提供方向是推断。
5. `hair_audit.json` 的 `intersection_count` 含接触，`seam_contacts` 只认通过叉口坐标校验的接触；实穿、共面面积、折角、缺测及障碍另列。`passed` 与 `raw_passed` 不得混为一谈。`hair_work_order.txt` 提供分片和落点。静态检查不代表任意姿态无穿插。

## 4. 研发记录（仅限获授权的项目范围）

压缩记录用 Python 3.14 解释器。下面是本次限定的事件窗口，数据库由当前用户主目录解析，也可用 `--db` 显式指定已授权的只读副本。

```text
python tools/dsh_miner.py --keyword blender --limit 15 --from-seq 129361 --until-seq 176274 --rounds 38 --out .build/analysis/miner
```

只看脱敏技术摘要和证据状态，不对缺轮做插值。该工具不进入默认分析链。复盘见 [研发证据](RD_LESSONS_FROM_DSH.md)。
