# 从实际照片定位生成步骤

项目只有 [主入口](../main.py)。`build` 在工厂空场景内构造角色、安装菜单和骨权、打包，常规照片另开进程读取刚保存的工程。内层对照不调用装配代码。各角色的画师与几何标定均在各自的 `character.py` 中；摄影记录是输出，不用于描述角色。

## 首次制作与本地检查

先按[快速上手](../README.md#快速上手)安装命令行和宿主依赖。Windows 上建议在同一个 PowerShell 里运行构建。命令行与 Blender 内置 Python 分离：前者读配方、调宿主，后者在工厂空场景制模，随后由单独进程重开工程。宿主包应匹配其 Python ABI，避免向系统安装目录写依赖。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
foreach ($name in @("example", "gemini", "claude", "deepseek")) {
    $lib = ".build/$name/deps/addons/modules"
    if (!(Test-Path -LiteralPath $lib)) {
        py -3.13 -m pip install --only-binary=:all: --no-deps --no-compile --target $lib -r requirements-native.txt
    }
}
```

- 首次构建的纹理开销高于复用缓存。逐条启动 `build`，避免相机进程争用显存。
- 未改参数的常服写入 `.build/<角色>/`；带参数的试装写入独立子目录，长参数集用短标识。以 `build --dry-run` 报告的 `location` 为准。
- `assembly.json` 记录实际量体、相机和装配顺序，`native_calls.json` 记录调用路径和源摘要，`body_evidence.json` 是成装后的几何量测。它们是本地输出，不是源码配置。
- `--reference` 只在明确提供有权使用的工程时做同镜对照；摄影在内存中进行，不写回参照工程。
- 本文指向本地生成目录的链接仅供完成对应构建后使用；仓库首页插图独立存放在 `docs/images/`。

## 成装实测、独立裤口与开髋验收

1. 用 `python main.py build example --matrix fit` 生成[解剖与切面板](../.build/example/debug_matrix/anatomy_m9_closeup.png)，同一位无发、穿运动上衣与短裤的人台拍摄四向全身、四向肩腰至膝、六个髋腿视角以及骨架动作。球面描边不计入尺寸。
2. [切面模块](../common/section_sheet.py)按膝到同侧髋头的 20%、40%、62% 量取下、中、上段，70% 另查髋桥下端。在站姿求值后的世界坐标网格上，以股骨为法线切三角面，按边连接取包围骨轴的闭环；找不到唯一闭环即报错。长短径为最大/最小 Feret 卡径；长短比、圆度 `4πA/P²` 越接近 1 越圆，等弧长 360 点半径变异系数越小越匀。它们不能代替肌肉转面审图。
3. [实测记录](../.build/example/underwear_hair_False/fit_frames/section_record.json)保存了双侧四站的平面基、原点、来源网格、轮廓和量值；包括中性及四个单轴各两端。默认青线对等面积虚圆；要叠加版本对照，将先前相同角色、相同参数的实测记录另存为 `fit_frames/previous_sections.json` 再复拍，橙线为旧版实测。旧数据仅在拼板时可选读取，制作不需要它。 角色或控制项不符时不混叠，保留旧记录并在图板标记。
4. [股骨弓](../common/leg_line.py)连接膝与股骨头；膝上、肌腹、近端半径给出二次弧，肌腹按方向和轴向分配，不对内侧单独裁切。[体量场](../common/mass.py)使衣料、关节和轴距随围度一起变化。[骨盆桥](../common/pelvis.py)在中线保留骨盆支撑，向腿口逐步交权。左右 `HipFan` 形态键由两侧髋头和本侧膝点的三段世界距离驱动，余弦定理给出股骨沿髋轴的外展分量；与相机、角色朝向和整体缩放无关。运动裤与皮肤使用同一补偿场。
5. [动作记录](../.build/example/underwear_hair_False/fit_frames/fit_record.json)中的 `midline_mm` 以髋头中点为零、向上为正，记录正中矢状面交线最低点。`hip_fan` 为实际驱动强度，`contacts` 非空时记录异常对象、相交三角形对数及世界空间范围。全档 42 组：中性 1、单轴端点 8、动作取景 9、端值动作 24；其中有同姿不同向镜头，并非 42 个独立关节角度。

## 运动装和衣片复拍

在项目根目录按需运行，原生宿主与授权开关见 [使用说明](../README.md)。摄影只在首份可编辑工程保存后进行；调参和动作只影响当前摄影进程。

```powershell
python main.py build example --matrix fit
python main.py build example --inside
python main.py build gemini --inside
python main.py build claude --inside
```

|成片|观察内容|
|---|---|
|[基础人台近景](../.build/example/debug_matrix/hip_thigh_closeup.png) · [分档侧后](../.build/example/debug_matrix/hip_thigh_angles.png)|运动层正、微仰、前斜、背、侧、后斜；大腿围、髋宽、后片纵深、整体体量单轴 −1 / 0 / +1。|
|[真实骨架动作](../.build/example/debug_matrix/hip_thigh_motion.png) · [各轴端值动作](../.build/example/debug_matrix/hip_thigh_stress.png) · [关节细部](../.build/example/debug_matrix/limb_closeup.png)|屈髋 30°、60°，左右外展 16°、32°、45° 和组合姿势。肩腋、肘、膝前后及踝背使用同一运动装人台。|
|[日常装](../.build/_selftest/m8/example_thigh_closeup.png) · [短裙](../.build/_selftest/m8/gemini_thigh_closeup.png) · [长裙](../.build/_selftest/m8/claude_thigh_closeup.png)|每张第一排为常服平视，第二排仅关外装，第三排和第四排是同一短裤独立裁片；第四排为正底及两个斜底视角。斜下方的衣料镜头不含人体或外裙。|

`--matrix seams` 是只复拍基础角度和动作的快捷档，`--matrix fit` 才生成完整六张板。两者都用于基础运动装人台。完整档额外在各轴两端交叉检查屈髋与外展，细节见[近景记录](../.build/example/underwear_hair_False/fit_frames/fit_record.json)。`--inside` 在已有同工程三视之外生成服装板与工程旁的 `garment_fit.json`。

- [骨盆支撑环](../common/pelvis.py)在原腰、腿分辨率之间分流，内缘初始切向横展，终点匹配腿截面。衣片与皮肤共用骨盆、左右大腿的渐变骨权。
- [裤片裁剪](../common/basics.py)按周向各列确定裤口；短款沿实际弧长走线，较长款从腿的连续截面取样。贴邻衬层由各自角色入口在 `ART_BASICS` 中列出，公共层按实际外片让量。
- [接触记录](../common/fit_sheet.py)核对短裤与腰髋、腿和相邻衣片的求值后三角面，另查左右腿互交以及两腿、短裤与髋桥各自的非相邻面自交。暂时关闭反壳描边并采用渲染细分，随后恢复。空记录只表示所测姿势无这些相交，不是对任意动作的保证。
- [刚性挂件](../common/legs_v8.py)在髋桥完工后沿实际挂座的径向求交。刚体绕切向旋转，使上座和下端的投影净距相等，再整体平移至设定值；不按点压扁金属或逐节改链。`--inside` 另在姿态求值后测量挂件与对应支承层有没有相交，并把各组件的顶点到支承面最小抽样距离写入 `garment_fit.json` 的 `mount_gaps_mm`（毫米），不是任意面之间的严格全局极小值。
- [肘部接缝](../common/seams.py)使用 36 列等位等权开口；[膝部](../common/legs_v8.py)在原胫骨轴上分配前后转折；[踝足](../common/feet.py)保留趾床和接地边界。

## 形态与头颈实拍

|先看什么|原生照片或分板|读图方式|
|---|---|---|
|无发头壳|[六向与双耳微距](../.build/example/debug_matrix/bald_head_turnaround.png) · [两档头颈](../.build/example/debug_matrix/head_neck_stress.png) · [原组合及边界](../.build/example/debug_matrix/head_neck_limits.png)|指定的两档分别为 1.52 m / 1.12 / −0.50 与 1.78 m / 0.90 / +0.70，另外保留 1.48 m、1.82 m 与原短颈预设。|
|六种比例|[三向并排](../.build/example/debug_matrix/archetype_6_matrix.png) · [脸近景](../.build/example/debug_matrix/archetype_faces.png) · [组合](../.build/example/debug_matrix/archetype_matrix.png)|一组从左到右为正、侧、背；头身比为成品站高除以置姿颅顶到下颏高度。|
|体态与围度|[重点曲线](../.build/example/debug_matrix/curve_slices_matrix.png) · [身高 × 体量](../.build/example/debug_matrix/body_params_matrix.png) · [全部单项](../.build/example/debug_matrix/measurements_matrix.png)|体量按行 −1 / 0 / +1，身高按列 1.55 / 1.65 / 1.75 米。单项矩阵每格为正、侧两个镜头。|
|身体分板|[颈肩](../.build/example/debug_matrix/measurements_neck_shoulders.png) · [骨架](../.build/example/debug_matrix/measurements_frame.png) · [站姿与体量](../.build/example/debug_matrix/measurements_posture.png) · [躯干](../.build/example/debug_matrix/measurements_torso.png) · [臀腿臂](../.build/example/debug_matrix/measurements_limbs.png) · [身段](../.build/example/debug_matrix/measurements_proportions.png)|每行只改一个轴，中央为中性。相机高度 0.91 米、垂直视野 1.96 米、横线每格 10 厘米。|
|头脸分板|[十六格](../.build/example/debug_matrix/face_params_matrix.png) · [单项总览](../.build/example/debug_matrix/face_details.png) · [颌颊](../.build/example/debug_matrix/face_details_contour.png) · [眼部](../.build/example/debug_matrix/face_details_eyes.png) · [色调](../.build/example/debug_matrix/face_details_tones.png) · [头型](../.build/example/debug_matrix/face_details_skull.png) · [耳部](../.build/example/debug_matrix/face_details_ears.png)|单项总览为真实正面与 90° 侧面。十六格最后一列前三格只用于比较联合变形。|

- 六组实测头身数按板上顺序为 **5.67、6.44、7.53、7.21、6.42、7.51**，相同地平线和取景。两组接近 7.5 头身的预设可直接对比肩宽、脊柱姿态、腰线和四肢体量。
- `weight` 的独立高值在重点曲线板左上角第三格：[正面](../.build/example/underwear_hair_False/matrix_frames/measurements_9_2.png) · [侧面](../.build/example/underwear_hair_False/matrix_frames/measurements_9_2_side.png)。此处只有体量变化，站高固定 1.70 米；另外的九组对照用于检查身高和体量的叠加。

## 如何生成与换装

- [统一参数](../common/controls.py) 可直接改，也可在 [角色入口](../example/character.py) 覆盖。六组预设按同一轴并列；含义、范围与命令见 [README](../README.md)。
- 角色差量集中在入口中：先改顶部 `BODY`，再按需查看 [example](../example/character.py)、[gemini](../gemini/character.py)、[claude](../claude/character.py) 的 `parameters()` 映射。例如 `"toon": ART_TOON` 指向该文件的材质差量；不再给每个角色复制骨架和菜单。[数学配方](M9_RECIPES.md)说明如何改发束、眼口、衣饰和鞋履。新增分区时用 `ART_` 加分区名大写定义字典常量，映射键使用小写。无需增加子包。
- [装配器](../common/production.py) 首先统一创建头、手和躯干，角色回调加入发束和可拆卸外装；[收尾工艺](../common/foundation.py) 必须经过腰胯、真实足形、连续颈面和常驻运动打底。不是将已做好的成品当源文件再修，也没有第二个人台。
- `p.detail` 注册外装。按实际对象归层，不假设一次操作只往列表末尾追加。`tailor(ctx)` 可以登记绑定后量体；此时已精修腕部并生成打底。只能放量外装及其附属物。
- Claude 在[衣装入口](../claude/parts/top.py)声明支承组；[外衣余量](../common/garment_allowance.py)沿腰腕射线、袖口折返和肩胸支承迭代。Gemini [荷叶与裁片](../gemini/parts/gemini_skirt.py)在制版时处理起伏，[掌腕融合](../common/complexion.py)只混合材质与内侧墨线。
- Example、Gemini、Claude、DeepSeek 的站高分别为 1.700、1.665、1.723、1.600 米。`measurement.heads` 为脚底至头顶 / 头顶至颏，`head_draft_scale` 从[绑定态颅骨](../common/placement.py)解得。参照使用新版同一相机，不缩放原件或配准；不同站高的原始图差不能用作等值重构的误差基线。
- [体型](../common/mass.py)、[姿态](../common/posture.py)、[身段](../common/stature.py)、[颅骨耳廓](../common/cranium.py)、[中庭与眼角](../common/features.py) 共同作用于原始绑定空间。[落地](../common/fitting.py) 处理真实网格、每个绝对形态键、骨端和动态链；相对偏移取变形后两端的差。最后只校准米制站高和地面。
- [颈肩](../common/cervical.py) 将躯干 192 列直接延续到斜方肌和颅底，肩带在这个实际曲面上采样。[骨盆](../common/pelvis.py) 常驻有权重的四边面桥片，三道接边与腰和腿共位、共享权重，不等于把全身焊成单个网格。[赤足](../common/feet.py) 接入同一双腿；正式鞋姿在[鞋腔适配](../common/footfit.py) 中保留足弓、脚趾及甲床。
- [皮肤](../common/complexion.py) 保留图集细节和光照，颅底用枕部过渡色连接后颈。无发正侧背、前后斜、顶视和耳部局部实拍直接重开保存的工程；[摄影器](../common/photography.py) 在原生保存后从原始点列逐格换参数，不拿上一格叠加，也不改回已保存的工程。
- [同工程换装](../common/wardrobe.py) 分为 00 身体与五官、01 运动打底、02 外装与鞋饰、03 发型。打开默认穿衣工程，在大纲视图点掉 02 的眼睛即可查看内部；要在渲染中隐藏，关闭同一集合的相机图标。00、01、03 和骨架保持原位。
- [衣内摄影](../common/photography.py) 使用默认穿衣文件另起无头进程，关闭 02 的渲染可见性，保留手势与脚掌穿鞋时的角度和离地量。没有替换身体、把脚另摆平或切换姿势，因此这张板不能拿来判定赤足站姿落脚。
- [原始机位与每格参数](../.build/example/underwear_hair_False/matrix_frames/photographs.json) · [两档与边界](../.build/example/underwear_hair_False/neck_frames/photographs.json) · [装配清单](../.build/example/underwear_hair_False/assembly.json)。照片用于检查所拍姿势，不能证明所有连续参数及动作中间帧都没有相交。

## 从图片回到代码


|想看的部位|打开源码时先看|不同角色怎样使用|
|---|---|---|
|头型和侧颜|[头部入口](../common/head.py) → [连续头壳](../common/head_v8_watertight.py)|唯一一套闭壳。眼窝、下颌、耳廓和耳垂几何在同一公模中生成；耳坠读实际支承面并随耳部参数。|
|虹膜、睫毛、开口|[光学和睫束](../common/face_v8.py)、[眼睑](../common/eyemotion_v8.py)、[唇袋与牙舌](../common/oralmotion_v8.py)|三套都生成实体角膜、虹膜和眼口。冷淡眼裂由睑缘曲线定义，不以预设眨眼代替；左右眼可有不同颜料。|
|肤色与菜单|[画师](../common/facedraw.py)、[双通道图集](../common/atlas.py)、[绑定](../common/expressions.py)|入口先选艺术表，再配置画师。实体口型不再重复画静态口线。|
|指节、掌肉、手腕|[静息手型](../common/hand_rest.py)、[掌网](../common/handnet.py)、[造手](../common/hands.py)、[腕与甲](../common/hands_v8.py)|统一造手器先制作带权重的掌面和指甲，装配时统一使用连续腕。后置修形跟随绑定骨。|
|颈、肩、腰和腿|[躯干](../common/body.py)、[臂根](../common/shoulders_v8.py)、[腰胯](../common/form_v8.py)、[腿](../common/legs_v8.py)|示例直接穿在精修身形上；Gemini 先做独有衣片，再让衣片随身体变形。Claude 的外装只做裙服与长靴，身体和五趾足由公共人台生成。|
|脚背、鞋头和地面|[鞋面](../common/shoes.py)、[鞋楦](../common/shoelast_v8.py)|基础公模直接续接足部与趾甲；Gemini角色加定制带扣、厚底与腿饰。长靴不强制复用短鞋轮廓。|
|发冠、分束与转面|[导轨与挂链](../common/groom.py)、[发片](../common/hairsheet.py)、[转面与贴合](../common/strand_math.py)、[分叉和弯带](../common/hairfan.py)|共用分缝、引导、截面和动态链；不同的疏密、控制柄、贴合面与染色由各自造型决定。|
|服装触感|[画笔](../common/fabric_paint.py)、[缝线](../common/stitch.py)、[双色染料](../common/cloth_dyes.py)、[双层衣片](../common/cloth_panels.py)|织纹、浮雕、接缝与放褶用同一批几何和画布原语。具体花稿、色值及分槽计划在角色包内。详见[部件索引](M10_COMPONENTS.md)。|
|骨架与动态链|[装配上下文](../common/rig.py)、[链](../common/rig.py)、[绑定](../common/rig.py)、[抬臂校正](../common/raise_psd.py)|人物均从一份 `Ctx` 进入，动态链随所需发量、衣裙和饰物追加。|

## 角色成品对照

上、下排含义取决于对照类型：正式件对照为**原件只读 / 新版全装**，衣内对照为**同一新版全装 / 同一新版仅隐藏外装**。

|角色|穿衣四视|面部|冷重开后的常驻打底|实际装配|
|---|---|---|---|
|[example](../example/character.py)|[正侧背斜](../.build/example/turnaround.png)|[脸部与侧颜](../.build/example/portrait.png)|[同工程衣内](../.build/_selftest/m6/example_inside.png)|[网格、层与参数](../.build/example/assembly.json) · [保存后的三视](../.build/example/inside/photographs.json)|
|[gemini](../gemini/character.py)|[正侧背斜](../.build/gemini/turnaround.png)|[脸部与侧颜](../.build/gemini/portrait.png)|[同工程衣内](../.build/_selftest/m6/gemini_inside.png)|[网格、层与参数](../.build/gemini/assembly.json) · [保存后的三视](../.build/gemini/inside/photographs.json)|
|[claude](../claude/character.py)|[正侧背斜](../.build/claude/turnaround.png)|[脸部与侧颜](../.build/claude/portrait.png)|[同工程衣内](../.build/_selftest/m6/claude_inside.png)|[网格、层与参数](../.build/claude/assembly.json) · [保存后的三视](../.build/claude/inside/photographs.json)|

带 `--reference` 时，输入仅供成装照片的独立参照进程读取。命令后的 `--inside` 只对本次创建的穿衣成品执行。图板均基于原生镜头，不用检查报告代替人工观感。
