# 从少量输入到能复拍的成装

## 新建与编辑

在根目录 `python main.py new 雨青`，然后 `python main.py inspect 雨青`。新包只复制示例的入口和 Python 部件，按 [README](../README.md) 准备宿主依赖后再正式构建。先改 `BODY = Params(...)`；未给的轴使用 [Params](../common/controls.py) 定义。只想加宽肩、缩短刘海或换发色，不需要改网格。

|想改什么|直接改什么|计算在哪一层|
|---|---|---|
|肩线、腰线、四肢丰满度|`BODY` 的 `shoulder_width`、`waist_cinch`、`thigh_fullness` 等；先单轴，再试组合|[肩腰](../common/seams.py)、[体量](../common/mass.py)、[股骨弧](../common/leg_line.py)作用在共用人台、衣片及绑定上。|
|层发长度或分缝|[层发配方](../example/character.py)的 `hem_mm`：额前 `fringe`、耳前 `sides`、枕后 `mantle`；减小 5 表示在绑定空间向下 5 毫米。`part_mm` 管底扇分缝。|[导轨配方](../common/lock_curves.py)把梢高交给本组、内衬和分缕，再由[发片](../common/layered_hair.py)按真实弧长布置转面、宽度和动态链。|
|微调一束发|`combs` 的束名 → 站数或母束、根、相对梢、半宽、转角、三条弓高。首尾弓高和梢宽不必再写；直接给同组前一束的名称即可镜像。|夹紧 B 样条在局部支撑区求值；旋角与横向一起镜像，耳侧和分缝可用差量保持不对称。|
|眉眼、唇、眼神光|用 `ART_FACE_V8` 的睑缘站位、上睫尖梢、虹膜分组和反射；`ART_EXPRESSIONS` 指定静息唇弓。|[几何展开](../common/profile_curves.py)、[光学层](../common/face_v8.py)与[表情次序](../common/expression_menu.py)驱动真实眼口，妆容不重复绘眼口。|
|头皮分区|[头皮邻接环](../claude/character.py)按方向排列相邻束，共用发界不要再写两次。|[分缝](../common/scalp_curves.py)处理镜像、恒加速角步、分叉、同缝闭合和脊线。|
|针织、金线、折边或开口|`ART_TOON` 设材料档和命名前缀；`ART_BASICS.cut` 设裁片高度和贴衬对象。`ART_STITCH` 只列另用的线色。|[基准](../common/drafting.py)、[材质](../common/tone_recipes.py)与[贴身衣片](../common/basics.py)。首匹配的前缀要放在较宽的前缀前面。|
|鞋头与筒身|[鞋楦](../gemini/character.py)采用每段 `(终站, 可选控制柄, 终值)` 表示直线或二、三次 Bézier。|[纸样曲线](../common/last_curves.py)按足前距或实际胫高放样，保留滚边、足垫和缝合位置。|

`parameters()` 只将 `ART_分区名` 字典与小写分区直连，不调用外部脚本。[准备阶段](../common/foundation.py)在任何渲染模块启动前展开数学配方，之后叠加公共骨架和量体基准。角色不指定抬臂资源路径，需用旧抬臂校正的衣装只给 `{"enabled": True}`；两份预烘焙表是既有资产，不是可以用新代码重算的输出。其余角色曲线没有二进制参数包。

## 第一批已复用的部件

- [刚性附件](../common/legs_v8.py)：`followers` 指定部件前缀、`rigid` 指定附件名称前缀、`seat` 支承物和 `clearance_mm` 安装净距。使用真实衣面与腿面求安装方向及俯仰，不需跟着围度反复试深度。

- [花瓣](../common/petal.py)：半宽曲线及正反截面生成闭合曲面，径向二次高度、卷边和沟深可分开调；同一环排也用于珠心、车削和穹顶。[实装](../claude/parts/flower.py)保留材质、缺瓣、种子取样顺序和局部轴向。
- [抽褶](../common/pleating.py)：积分正弦转角的单位切向，按布长采样；重复边、非等宽褶列、内衬绕序和卷边共用一套面格。[Gemini 裙装](../gemini/parts/gemini_skirt.py)与[Claude裙](../claude/parts/skirt.py)各自决定裁区、装配和贴图。
- [回折与飘带](../common/ribbon_surface.py)：宽度展开、斜裁和 V 口由[Claude](../claude/parts/bow.py)与[Gemini](../gemini/parts/gemini_ribbon.py)共同调用。回环与垂带使用各自标架，不能只靠翻转法线互换。

## 工具与后续边界

现有十一件单文件工具。输入和报告留在仓外或忽略的构建目录，工具不直接更改角色。详见[命令与坐标约定](WORKFLOW_FOR_WEAK_LLMS.md)。

|已有工具|能直接使用的结果|不能从中推出什么|
|---|---|---|
|[整图](../tools/analyze_all.py)、[身体](../tools/body_analyzer.py)、[体素](../tools/voxel_hull.py)|多视图分栏、测量和不确定度、轮廓交集|被衣服遮挡的身体真值和可变形面流|
|[脸](../tools/face_analyzer.py)、[眼](../tools/eye_analyzer.py)|侧面曲线、眼裂边界、可见虹膜与亮斑|被遮挡眼球的三维深度|
|[头发](../tools/hair_fitter.py)|发片拟合、选项、导出与回放|每条分缝的手工走向与动态骨链归组|
|[原片差异与单图色卡](../tools/visual_diff.py)|同尺寸分区误差、热图；单图按前景及手工区域输出暗、中、亮图像色与覆盖比例|不是固有色反解，不估算金属度，也不自动修图|
|[工单](../tools/purity_audit.py)、[研发记录](../tools/dsh_miner.py)|源文件边界、引用和重复项；可选的匿名经验索引|静态结果不代表装配、动作或图像已经验收|
|[衣装](../tools/wardrobe_reader.py)、[覆盖量](../tools/source_coverage.py)|四种可见投影、三色与候选挂点；核验整行字段和值|固有色、隐藏深度、动态链、装饰语义和手工曲柄|

[本轮已提取的共用算法](M10_COMPONENTS.md)可直接使用。下表保留作为进一步减少手工设计的方向，并非声称可从一张图恢复完整工程。

|建议次序|仍然较重的角色代码|提炼目标与配套工具|验收条件|
|---|---|---|---|
|1 · 服装纸样|[长裙](../claude/parts/skirt.py)、[上装](../claude/parts/top.py)、[短裙](../gemini/parts/gemini_skirt.py)|在现有参数化纸样之上，提取腰口高度、半径、褶数、褶相位和边饰周期，遮挡区要求人工锚点。|核对缝长、面序、材质槽与 UV 方向；标准、举臂、屈髋、外展及极值档独立审图。|
|2 · 发型与装饰|[长发](../claude/parts/hair.py)、[分束](../gemini/parts/gemini_hair.py)、[珠宝](../gemini/parts/jewels_v6.py)|结合已参数化的扇面、弯带和金工，从多视图提取发流、对称轴、中心、轮廓和重复件间距，按置信度输出稀疏控制柄。|对照发根连续性、束数、尖端和关键角度遮挡；检查嵌座净距、左右不对称和骨链次序。|
|3 · 图案和材料|[分区涂绘](../gemini/parts/paint_v6_tex.py)、[裙纹](../claude/parts/skirt_paint.py)、[上衣图案](../claude/parts/top_paint.py)|从现有区内取色延伸到多视角同材质配对、主纹方向和织距估计；用路径笔刷与参数图案生成重复纹样。|在不同光照下复拍，分别报告高光、阴影和边缘误差，不用白底面积拉低误差。|
|4 · 通用接口|[鞋面](../gemini/parts/footwear.py)、[长靴](../claude/parts/skirt_boot.py)及上述模块|统一每个组件的单位、镜像、允许范围、缺测提示和可复制的 Python 差量片段；工具只输出建议。|独立新建一个没有专属算法的角色，编辑少量参数后冷建和同机位复拍，重跑独立工单。|
