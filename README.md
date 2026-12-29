# ModelGenerator · Python 角色制作

只有一个启动入口 [main.py](main.py)。[example](example/character.py)、[gemini](gemini/character.py)、[claude](claude/character.py) 都通过 [同一装配器](common/production.py) 从源代码生成可编辑工程，再由另一个禁脚本进程直接打开该工程拍摄。没有另一套用于展示的人台。

## 直接改形

日常修改只需打开 [example 的 BODY](example/character.py)。[Params](common/controls.py) 是所有角色共用的高层量体输入，命令行覆盖同名字段（下划线写成连字符）。参数在**生成时**应用，保存的是可编辑网格、骨权和形态键，不是需要运行脚本的滑块。

```powershell
# 首次准备见下方“制作环境”和“直接制作与看图”。以下命令按需要单独运行。
python main.py build example --bald-head
python main.py build example --matrix styles
python main.py build example --matrix
python main.py build example --matrix fit
python main.py build example --inside
python main.py build example --preset tall --neck-length 0.55 --eye-aspect 0.9 --no-hair --undress
python main.py build gemini --inside
python main.py build claude --inside
```

### 四层控制

`height` 表示站高，范围 1.48–1.82 米，无差量时为 1.70。`head_units`（5.5–9.2）定义设计稿中性头身数，`head_pivot`（0–1.5）沿头骨指定缩放支点；连同站高和姿势，渲染成品的实际头身数另计。`head_ratio` 0.85–1.18，`eye_size` 0.78–1.22，`eye_aspect` 0.75–1.25，`eye_spacing` 0.82–1.18；这四项是以 1 为准的倍率。下面其余连续量均为 −1 至 +1，默认 0。

|层次|参数和方向|
|---|---|
|身段|`height` 按身高改变头身比、腿比、脊柱和肩胯关系。`head_ratio` 增大头占比，`neck_length` 延长颈段，`neck_slim` 收细，`leg_ratio` 增加腿长。|
|骨架|`shoulder_width` 肩宽、`shoulder_slope` 从溜肩到平肩、`ribcage_width` 胸廓横宽、`waist_height` 腰线高度。|
|体态|`pelvis_tilt` 骨盆倾角和腰窝曲率、`chest_posture` 从收肩到舒展。|
|体量|`weight` 整体体量而非公斤，命令行也可用 `thin`、`standard`、`full`。`bust_size` 胸围、`bust_perk` 上胸重心、`waist_cinch` 正值收腰、`hip_width` 髋宽、`glute_fullness` 后向纵深。|
|四肢|`arm_softness` 上臂和前臂围度、`thigh_fullness` 大腿围、`calf_shape` 小腿肌腹。|
|头颅和耳|`skull_width` 颅宽、`skull_depth` 枕部纵深、`skull_roundness` 颅顶圆度、`ear_size` 耳廓大小、`ear_flare` 耳轮外展。|
|脸部|`face_shape` 为 `round / standard / long`，`jaw_sharpness` 下颌收窄、`midface_ratio` 中庭长度、`cheek_fullness` 脸颊饱满度。|
|眼睛|`eye_size` 大小、`eye_aspect` 眼裂高度倍率、`eye_spacing` 眼距、`eye_tilt` 负值下垂、正值上扬。|
|外观|`skin_tone` 依次为 `original` 原设、`porcelain` 冷白、`warm` 暖白、`natural` 自然暖黄、`tan` 小麦。`hair` 布尔值；`--hair / --no-hair`。|
|衣装|`outfit="full"` 默认常服内常驻身体和运动打底。`--undress / --base-body / --outfit underwear` 省去外装，仅制打底。`build --inside` 先保存常服再冷重开，拍第二排时**只关闭外装集合的渲染可见性**，不再建模，不改姿态。|

预设 `petite / soft / tall / hourglass / pear / athletic` 共用一套成年风格化运动人台。命令行显式单项优先于预设，预设优先于作者的 BODY。用 [头颈专项](.build/example/debug_matrix/bald_head_turnaround.png)、[两档颈肩复核](.build/example/debug_matrix/head_neck_stress.png) 和[复合边界](.build/example/debug_matrix/head_neck_limits.png) 先查头型；`--matrix styles` 只拍六型，`--matrix` 拍完整低中高分项。两种矩阵和头颈专项均默认无发，所有镜头均穿运动打底或常服。

默认常服保存到 `.build/<角色>/`，其余试装用参数区分子目录，长参数集自动使用短标识。查看命令最后的 `output` 可定位实际工程。头颈和全量实拍板在 `.build/<角色>/debug_matrix/`，无发打底的原片在 `.build/<角色>/underwear_hair_False/`。

## 直接制作与看图

```powershell
$env:MODELGEN_ALLOW_BUILD = "YES"
$env:MODELGEN_EXECUTABLE = Read-Host "输入 Blender 可执行文件的绝对路径"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python main.py build example --expressions
python main.py build gemini --expressions
python main.py build claude --expressions
```

在项目根目录逐条运行。首次制作会生成掌纹、图集、织物和材质，耗时明显高于复用同一配方画稿。一次只做一个角色，避免多个相机进程争抢显存。默认拍正、侧、背、前斜、脸部正面、侧面与前斜面；可省略 `--expressions`。

`--matrix fit` 自动生成[双侧股骨切片与全身板](.build/example/debug_matrix/anatomy_m9_closeup.png)，实拍无发运动装人台、四轴端点、屈髋 30°/60°、外展 16°/32°/45° 和肩肘膝踝；`--matrix seams` 只复拍接缝与动作。`--inside` 还会为默认成品生成 `.build/_selftest/m8/<角色>_thigh_closeup.png`，四排依次为常服、隐藏外装、独立短裤、独立裤片底视与两种斜底视。后两排先排除其它全部几何；独立裤口测量见 `garment_views/photographs.json` 的 `cuffs`。详见[近景审图与重拍说明](docs/PRODUCTION.md)。

`--inside` 的两排三视在 `.build/_selftest/m6/<角色>_inside.png`。也可以自己打开成品，仅关闭大纲视图里的「02 · 外装与鞋饰」，身体、发型和运动打底保持原位。原生镜头与相机记录在对应工程旁的 `inside/`。

默认常服输出在 `.build/<角色>/`：

- `Model_<角色>.blend`：全身原生工程。打开「表情 Expressions」工作区，在同名对象的修改器里切换，首项复位。无需允许自动运行脚本。
- `turnaround.png`、`portrait.png`：全身和脸部拼板；原片在 `renders/`。`expressions.png` 是开启表情拍摄后生成的原生菜单镜头。
- `--reference` 后可显式传入一份授权只读参照的路径。摄影在内存中统一相机，不向参照保存，原件画面在 `reference/`，拼板上排为参照、下排为独立制作。制作本身不使用这份文件。
- `assembly.json`、`native_calls.json`：实际制作步骤和按执行顺序记录的 Python 函数、源码位置与指纹，用来找改图时该看哪处代码。它们不是角色配置，也不能替代人工观感。
- `body_evidence.json`：以当前成装量双腿四站、耳壁与画布、五官实体和形态键；支承面的整件相交对与故意嵌接的面分开列出。

## 公开源码与本地产物

- 只需从仓库根目录运行主入口。本页与[制作索引](docs/PRODUCTION.md)中的 `.build/` 链接指向**本地生成**的工程、照片或工单；刚下载的源码不带这些文件。按需要运行 `build` 生成。
- 代码检查：`python tools/purity_audit.py --root . --out .build/audit`。审阅工单列出三份角色入口中分区常量的定义行及其绑定行，静态检查不导入角色。
- 参考图与角色形象的许可和源码不同，见[许可说明](docs/NOTICE.md)。本地素材、日志和个人设置不要加入提交。

## 制作环境

离线解释器使用 [requirements.txt](requirements.txt)；原生宿主另用 [requirements-native.txt](requirements-native.txt)。本地制作使用 Windows、Blender 5.3.1 和其内置 Python 3.13 / NumPy。若迁移到干净目录，先装相同 ABI 的二进制依赖，不修改系统宿主。已有依赖时不要重复安装。

```powershell
python -m pip install -r requirements.txt
foreach ($name in @("example", "gemini", "claude")) {
    $lib = ".build/$name/deps/addons/modules"
    if (!(Test-Path -LiteralPath $lib)) {
        py -3.13 -m pip install --only-binary=:all: --no-deps --no-compile --target $lib -r requirements-native.txt
    }
}
```

## 新角色怎么接

[部位、实际配方与实拍图的逐项索引](docs/PRODUCTION.md)

`python main.py new 名字` 按示例创建独立的 Python 角色包：复制入口及 `parts/` 里的 Python 部件，不带缓存或私人参考图。示例的[层发导轨与造型设置](example/character.py)随配方复制，[通用造发器](common/layered_hair.py)只保留一份。支持中文标识符且不覆盖同名目录。实际制作前为其准备上面的宿主依赖。改动角色源码后重跑 `python main.py build 名字`，直接查看正侧背和面部。`list`、`inspect` 与 `build --dry-run` 只阅读制作配方，不生成替代模型。

- 每个角色的 `character.py` 保存自身的美术差量。共用骨架、运动菜单、布料和五官配方由[装配前展开](common/foundation.py)统一生成。先改顶部 `BODY = Params(...)`；要细调则从 `parameters()` 的显式映射查找同文件下方的 `ART_*` 分区常量。`design()` 声明相机和装配规格，`model()` 决定部件顺序；`parts/` 只写独有造型。
- 参数索引：[基础人台](example/character.py) · [星光](gemini/character.py) · [花穗](claude/character.py)。按单位修改，不要给有序菜单和画布重排键。[曲线编辑及后续可选工作](docs/M9_RECIPES.md)列出了实际字段、算法与工具边界。
- [头壳](common/head.py)、[画师](common/facedraw.py)、[立体眼口](common/face_v8.py)、[睑缘与睫束](common/profile_curves.py)、[表情](common/expressions.py)、[手](common/hands.py)、[躯干](common/body.py)、[腿型](common/legs_v8.py)、[脚掌与足弓](common/feet.py)、[鞋楦](common/shoelast_v8.py)、[骨架与动态链](common/rig.py)、[皮肤校正](common/raise_psd.py)、[发束](common/hairlock.py)、[发片](common/hairsheet.py)、[发色器](common/hairlook.py)、[头皮拼接](common/hairskin.py)、[材质](common/toon.py)、[刺绣](common/stitch.py) 均在公共层。
- 三份配方共用一个闭壳、眼球、角膜、睫束、唇袋、牙舌及形态键实现。眉颊与唇周柔光仍用画师。`ART_FACE_V8` 控制眼型和光学，`ART_EXPRESSIONS` 选择菜单与静息口形，不能切换成画在脸上的眼口。两种鞋腔只改变足姿和实衣余量。
- [两份抬臂校正输入](common/data/pose/)是已有的预烘焙数据，不是可丢弃缓存。固定位置、大小与内容摘要由独立工单核实，角色只选择是否启用。
- [独立立绘工具](docs/WORKFLOW_FOR_WEAK_LLMS.md) 单文件直接运行。看具体轮廓、红线、近景和源码；不要拿命中数或程序返回值评价画面品质。
- [部件与立绘出参](docs/M10_COMPONENTS.md)：从一张正面立绘取得裙长、摆宽、腰线、袖径、三色和装饰候选，粘贴到新角色试版；按实际输出核算可重建源码，不把所有数值表当成自动化。

## 许可

上游相关代码保留 DICE-LAB [MIT 许可](LICENSE)。角色、参考图、画师输出和模型不等同于代码许可。详见 [NOTICE](docs/NOTICE.md)：署名 ZipZipPipe 与 DICE_LAB、禁止商业使用，相关衍生按 CC BY-NC-SA 4.0。第三方素材权利仍归原作者。
