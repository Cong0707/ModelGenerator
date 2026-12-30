# 共用部件和立绘出参

长卷、嵌套钟裙、连续荷叶、饱满结和预设材质可直接按[最小装配例](M12_WAVES_AND_CLOTH.md)起步。

## 从正面图起版

输入为单人全身、近似正交站立、透明或均匀背景的授权原画。保留头顶和鞋底，区分画面左右。不要把侧照、裁片工艺照、三视图拼板当作正面全身。所有工具都是独立文件，不能互相导入或调用；只写使用者指定的结果目录。

```powershell
python -B -I tools/wardrobe_reader.py --front FRONT.png --out .build/analysis/outer
python -B -I tools/wardrobe_reader.py --front KIT.png --kit --out .build/analysis/kit
```

1. 先看 `overlay.png`。黄线为腰位、可见投影长度和摆宽，蓝圈是两侧袖片内切圆，洋红圈是装饰候选。`measurements.json` 保留取样点、坐标系、置信度、缺测和辅助来源。着色器的光照、透影及遮挡会改变颜色；三色是图像色，不是固有色反解。
2. 检查 `plate.md` 中的字典，复制到[新建角色的入口](../example/character.py)，在 `parameters()` 的返回字典中登记 `"flat": ART_FLAT,`。已有同名表时只合并确认过的项，不要重复声明。运动层照片另用 `--kit`，只合并 `"basics": ART_BASICS,` 的可见主暗色，不覆盖裁口、跟随物或其它原有项。
3. `python main.py inspect 名字` 检查目标米数及分区。配好宿主依赖后，`python main.py build 名字 --inside`。日常模板在真实运动衣与外衣上加一件起版裙。定制角色不强套模板裙，它们保留自己的裁片，在装配报告中取得量尺和投射结果。
4. 查看 `assembly.json` 的 `flat_pattern`。正面射线只寻实际外衣首个命中面；每个命中包含面板名、求值三角面序号、世界米制点、法线和图中等面积半径。未命中为 `null`。它不是手工挂件的最终取向、骨权、厚度或背面定位。网格变化后必须重测。

|字段|含义和生效条件|
|---|---|
|`waist_z`、`skirt_length`、`hem_width`|相对整幅人物可见高度，分别为离地腰高、腰至主裙边的投影距离、下摆水平全宽。三项齐全才加模板双层裙；沿支承层留出安全量，窄摆测量不压缩腿或打底。|
|`sleeve_diameter`|局部可见直径，不是袖长或臂围。日常款袖口沿实臂截面放量，保留肩端纸样，拒绝把支承缩进太小的袖口。|
|`tones`|`top`、`skirt`、`trim` 各为暗、中、亮三种六位 sRGB。无足够色阶就不出该项。只把光亮色作为试版高光参考。|
|`mounts`|每项 `(x,z,r)` 均以人物全高为 1。画面右为正，横向相对人物中轴，鞋底为 0。候选可能是印花、折边或高光，必须对照原画。|

工具的 [观测与取色](../tools/wardrobe_reader.py) 和 [绑定空间纸样](../common/illustration.py) 分离。衣长不推测背面垂摆；发丝和手臂可能遮住腰口。自动结果不可靠时，另选输出目录，添加与输入同尺寸的二值 `--front-mask`、`--skirt-mask`、`--top-mask`、`--trim-mask`、`--sleeve-mask`、`--pin-mask`，或在运动模式用 `--bottom-mask`。`--axis-x` 以像素指定中线。`--pin-box x0 y0 x1 y1` / `--sleeve-box ...` 可重复，以左上为原点、右下不含；框需留出分色边界，不把框宽当实物宽。任何辅助项均标记为 `assisted`。已有输出不会被覆写。

## 计算角色代码占比

```powershell
python -B -I tools/source_coverage.py --root . --sample 名字=.build/analysis/outer/plate.md --sample 名字=.build/analysis/kit/plate.md --out .build/analysis/coverage
python -B -I tools/purity_audit.py --root . --out .build/audit
```

- [归属统计](../tools/source_coverage.py) 遍历真实角色包的全部 Python 源，包括入口、初始化、所有部件，物理行数包含空行和注释。`code` 另列非空非纯注释行。`parts/` 不是整个角色包，分母不可混用。
- `auto_exact` 仅对本角色、已显式绑定、同一行全部字段都在实测输出中且值相等的行计数。`auto_candidate` 为整行键齐但数值不同；不能相加冒充精确复原率。空壳、绑定、控制流、隐含默认值、手绘站位、其它角色样本、辅助或无自动声明的报告不算精确自动行。两项都不是生产耗时的比例。
- 每份独立候选记录均需保留图像、命令和报告的对应关系。报告声明不是签名，不证明文件未被修改。默认三份入口未必有 `ART_FLAT`；可为新设计直接给出纸样，不表示能复原定制礼装已有源码。

## 改部件时的入口

|要改什么|共用实现与职责|保留在角色的内容|
|---|---|---|
|发束和动态链|[分缝、导轨和挂链](../common/groom.py)、[发片和转面](../common/hairsheet.py)、[发束断面](../common/hairlock.py)、[成束和弯带](../common/hairfan.py)。控制站可直接走原站或保形插值，局部切向控制渐缩，挂接可按高度、最近点或转折点选根。|有序分组、分叉、轮廓站位、梳向和密度。|
|贴合与嵌接|[轨迹与避碰](../common/strand_math.py)、[闭合壳布尔和修缘](../common/shell_joint.py)、[逐角投影及逆蒙皮](../common/skin_transfer.py)、[骨架随动](../common/placement.py)。|接触策略、局部间隙和净空约束。已求解的自由链不重复挂接。|
|表面涂绘|[针线](../common/stitch.py)、[织纹、对称刺绣、蕾丝和镶面高光](../common/fabric_paint.py)、[局部染色](../common/cloth_dyes.py)。先生成日夜图与高度图，再隔离共享材质中需改的实际槽位。|颜料、图案布局、各通道标识和染色计划。绘制算法或线色变动需使缓存失效。|
|裙褶、翻边、披片|[放褶](../common/gathers.py)、[双层面与 UV](../common/cloth_panels.py)、[纸样弧长](../common/flat_pattern.py)、[区块](../common/panel_layout.py)、[飘带](../common/ribbon_surface.py)。|褶数、角度、不对称拼缝和花稿。不能用等距列替代非等距原稿。|
|袖山与束腰|[制版](../common/cloth_pattern.py)、[直曲袖管](../common/sleeve_cut.py)、[系带与扣眼](../common/cloth_trim.py)、[真实外装放量](../common/garment_allowance.py)。|腰节、杆长、袖片省道、饰边与织物余量，调整外装而不压回人台。|
|靴面、佩件、绳穗|[鞋面曲轨](../common/upper_surface.py)、[嵌座与金工](../common/ornament.py)、[扫掠](../common/sweep.py)。|鞋楦、穿孔、带路、配色、饰件造型及支点。|

## 回归顺序

保留上一阶段完整源码、原生工程、`renders/photographs.json` 和原片。分域冷建后核对相机目标、视幅、分辨率和采样相同，再逐幅运行 [视觉差异工具](../tools/visual_diff.py)。四向全身用 `--mode body`，正、侧、前斜肖像用 `--mode face`，不缩放不配准。比较 `native_姿势.json` 的网格、骨、链、表情和打包图片，以及 `body_evidence.json`、`garment_fit.json`。高位短裤按实际卷边独立测量，底视和斜底视不含人体。
