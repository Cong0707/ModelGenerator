# M6 · 从实际照片定位生成步骤

项目只有 [主入口](../main.py)。`build` 在工厂空场景内构造角色、安装菜单和骨权、打包，常规照片另开进程读取刚保存的工程。内层对照不调用装配代码。各角色的画师与几何标定均在各自的 `character.py` 中；摄影记录是输出，不用于描述角色。

## 直接审图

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

- [统一参数](../common/controls.py#L41) 可直接改，也可在 [角色入口](../example/character.py#L5-L20) 覆盖。六组预设按同一轴并列；含义、范围与命令见 [README](../README.md)。
- 角色参数均在入口中：先改顶部 `BODY`，再按需查看 [example](../example/character.py#L26-L46)、[gemini](../gemini/character.py#L21-L50)、[claude](../claude/character.py#L19-L43) 的 `parameters()` 映射。例如 `"rig": ART_RIG` 直接引用文件下方的骨架表。新增分区时用 `ART_` 加分区名大写定义字典常量，映射键使用小写。无需增加子包。
- [装配器](../common/production.py#L94-L110) 首先统一创建头、手和躯干，角色回调加入发束和可拆卸外装；[收尾工艺](../common/foundation.py) 必须经过腰胯、真实足形、连续颈面和常驻运动打底。不是将已做好的成品当源文件再修，也没有第二个人台。
- 外装部件通过 `p.detail` 注册。只有需要贴合的衣片才声明 `tailor(ctx)`；[调用位置](../common/foundation.py#L60-L66) 在连续皮肤形成之后、裁运动层之前。衣料内壁参数属于角色包，不放进公共身形函数。
- 花穗使用[腰封与护袖截面](../claude/parts/top.py#L1231-L1295)和[上衣裁口](../claude/character.py#L1555)留出衬层厚度；星光的[蕾丝下摆](../gemini/parts/hem_v8.py#L67-L71)与[打底裤口](../gemini/character.py#L1007)分开调节，[掌根](../gemini/parts/seams_v8.py#L10-L35)沿前臂轴从掌纹过渡到臂部着色。
- 两件默认成品按目标站高 1.70 米标定。`assembly.json` 中的 `measurement.bind_to_world` 记录米制校准倍数。复拍参照不调整原件大小，沿用新版的同一相机，因此正交图上可能有轻微尺度差，不应把像素重合度当作相似度。
- [体型](../common/mass.py#L200)、[姿态](../common/posture.py#L14)、[身段](../common/stature.py#L128)、[颅骨耳廓](../common/cranium.py)、[中庭与眼角](../common/features.py#L147) 共同作用于原始绑定空间。[落地](../common/fitting.py#L118) 处理真实网格、每个绝对形态键、骨端和动态链；相对偏移取变形后两端的差。最后只校准米制站高和地面。
- [颈肩](../common/cervical.py#L49) 将躯干 192 列直接延续到斜方肌和颅底，肩带在这个实际曲面上采样。[骨盆](../common/pelvis.py#L239) 常驻有权重的四边面桥片，三道接边与腰和腿共位、共享权重，不等于把全身焊成单个网格。[赤足](../common/feet.py) 接入同一双腿；正式鞋姿在[鞋腔适配](../common/footfit.py#L114) 中保留足弓、脚趾及甲床。
- [皮肤](../common/complexion.py) 保留图集细节和光照，颅底用枕部过渡色连接后颈。无发正侧背、前后斜、顶视和耳部局部实拍直接重开保存的工程；[摄影器](../common/photography.py#L77) 在原生保存后从原始点列逐格换参数，不拿上一格叠加，也不改回已保存的工程。
- [同工程换装](../common/wardrobe.py) 分为 00 身体与五官、01 运动打底、02 外装与鞋饰、03 发型。打开默认穿衣工程，在大纲视图点掉 02 的眼睛即可查看内部；要在渲染中隐藏，关闭同一集合的相机图标。00、01、03 和骨架保持原位。
- [衣内摄影](../common/photography.py#L251-L261) 使用默认穿衣文件另起无头进程，关闭 02 的渲染可见性，保留手势与脚掌穿鞋时的角度和离地量。没有替换身体、把脚另摆平或切换姿势，因此这张板不能拿来判定赤足站姿落脚。
- [原始机位与每格参数](../.build/example/underwear_hair_False/matrix_frames/photographs.json) · [两档与边界](../.build/example/underwear_hair_False/neck_frames/photographs.json) · [装配清单](../.build/example/underwear_hair_False/assembly.json)。照片用于检查所拍姿势，不能证明所有连续参数及动作中间帧都没有相交。

## 从图片回到代码


|想看的部位|打开源码时先看|不同角色怎样使用|
|---|---|---|
|头型和侧颜|[头部入口](../common/head.py) → [连续头壳](../common/head_v8_watertight.py)|同一头部生成器读解剖曲线，实体光学和贴绘是两种工艺。前者物理雕修眼窝、鼻与唇缘，后者保留贴绘头面。|
|虹膜、睫毛、开口|[光学层](../common/face_v8.py#L636)、[眼睑](../common/eyemotion_v8.py)、[口袋](../common/oralmotion_v8.py)、[睫毛](../common/lashes.py)|基础公模和星光角色的双眼逐侧使用同一个材质算法；一个同瞳，一个异瞳。花穗按自身画师表切换纹理和睫毛。|
|肤色与菜单|[画师](../common/facedraw.py)、[双通道图集](../common/atlas.py)、[绑定](../common/expressions.py#L185)|入口先选艺术表，再配置画师。实体口型不再重复画静态口线。|
|指节、掌肉、手腕|[静息手型](../common/hand_rest.py)、[掌网](../common/handnet.py)、[造手](../common/hands.py#L221)、[腕与甲](../common/hands_v8.py)|统一造手器先制作带权重的掌面和指甲，装配时统一使用连续腕。后置修形跟随绑定骨。|
|颈、肩、腰和腿|[躯干](../common/body.py#L336)、[臂根](../common/shoulders_v8.py)、[腰胯](../common/form_v8.py)、[腿](../common/legs_v8.py)|示例直接穿在精修身形上；星光角色先做独有衣片，再让衣片随身体变形。花穗的外装只做裙服与长靴，身体和五趾足由公共人台生成。|
|脚背、鞋头和地面|[鞋面](../common/shoes.py)、[鞋楦](../common/shoelast_v8.py)|基础公模直接续接足部与趾甲；星光角色加定制带扣、厚底与腿饰。长靴不强制复用短鞋轮廓。|
|发冠、分束与转面|[层发参数](../example/character.py#L502)、[分层造发器](../common/layered_hair.py)、[发束](../common/hairlock.py#L407)、[发片](../common/hairsheet.py)、[发根拼接](../common/hairskin.py)、[发光与发梢](../common/hairlook.py)|各角色只声明自己的发束组织和造型细节。不同轮廓不必每次调用所有拼接方法。|
|服装触感|[着色](../common/toon.py)、[缝线](../common/stitch.py)、[浮雕与金属](../common/costume_fx.py)、[厚衣片](../common/top_cloth.py)|图案、配色、饰品和布局归角色；线材、光照、笔触、浮雕和闭边方法归公共层。|
|骨架与动态链|[装配上下文](../common/rig.py#L189)、[链](../common/rig.py#L214)、[绑定](../common/rig.py#L367)、[抬臂校正](../common/raise_psd.py)|人物均从一份 `Ctx` 进入，动态链随所需发量、衣裙和饰物追加。|

## 角色成品对照

上、下排含义取决于对照类型：正式件对照为**原件只读 / 新版全装**，衣内对照为**同一新版全装 / 同一新版仅隐藏外装**。

|角色|穿衣四视|面部|冷重开后的常驻打底|实际装配|
|---|---|---|---|
|[example](../example/character.py)|[正侧背斜](../.build/example/turnaround.png)|[脸部与侧颜](../.build/example/portrait.png)|[同工程衣内](../.build/_selftest/m6/example_inside.png)|[网格、层与参数](../.build/example/assembly.json) · [保存后的三视](../.build/example/inside/photographs.json)|
|[gemini](../gemini/character.py)|[正侧背斜](../.build/gemini/turnaround.png)|[脸部与侧颜](../.build/gemini/portrait.png)|[同工程衣内](../.build/_selftest/m6/gemini_inside.png)|[网格、层与参数](../.build/gemini/assembly.json) · [保存后的三视](../.build/gemini/inside/photographs.json)|
|[claude](../claude/character.py)|[正侧背斜](../.build/claude/turnaround.png)|[脸部与侧颜](../.build/claude/portrait.png)|[同工程衣内](../.build/_selftest/m6/claude_inside.png)|[网格、层与参数](../.build/claude/assembly.json) · [保存后的三视](../.build/claude/inside/photographs.json)|

带 `--reference` 时，输入仅供成装照片的独立参照进程读取。命令后的 `--inside` 只对本次创建的穿衣成品执行。图板均基于原生镜头，不用检查报告代替人工观感。
