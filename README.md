# ModelGenerator

**用 Python 定义角色，在 Blender 里继续创作。** 改一行眼距、调整几处下颌曲线，或重做整件裙装，再运行同一条命令，就能拿到带骨骼、权重、材质和 23 项原生表情的可编辑 `.blend`。

![DeepSeek、Gemini 和 Claude 的成品半身实拍](docs/images/hero.jpg)

[快速上手](#快速上手) · [四个角色](#四个角色) · [调整体型](#调整体型) · [工作流](#工作流) · [许可与署名](#许可与署名)

这里的 AI 指角色的拟人主题。建模过程不调用文生 3D 服务，不需要模型权重，也不从现成角色工程抽取网格。几何、发束、衣片、纹饰与绑定由 Python 配方和共享生成器在本地构建。你可以追踪每一处修改、比较不同参数的结果，再把生成的工程交给美术继续编辑。

## 快速上手

### 1. 准备环境

以下为已验证的 Windows / PowerShell 流程：Blender 5.3.1、Python 3.13。先在仓库根目录打开 PowerShell，确认 `py -3.13` 可用。选一个角色，下面以 `deepseek` 为例。

```powershell
$role = "deepseek"
$env:MODELGEN_EXECUTABLE = Read-Host "输入 Blender 可执行文件的绝对路径"
$env:MODELGEN_ALLOW_BUILD = "YES"
py -3.13 -m pip install -r requirements.txt
py -3.13 -m pip install --only-binary=:all: --no-deps --no-compile --target ".build/$role/deps/addons/modules" -r requirements-native.txt
```

[命令行依赖](requirements.txt)和 [Blender 内部依赖](requirements-native.txt)分开安装。切换到另一个角色时，改 `$role` 并为它执行最后一行即可。已有对应依赖时不必重复安装。

### 2. 一行构建

```powershell
py -3.13 main.py build $role --expressions
```

首次构建会生成贴图和材料，耗时较长。命令先保存工程，再由另一个禁用自动执行脚本的进程重开它，拍摄七个固定机位和表情。只想看外形时可以省略 `--expressions`，表情菜单仍在工程内。

### 3. 打开角色

用 Blender 打开 `.build/deepseek/Model_deepseek.blend`。切换到 **表情 Expressions** 工作区，在同名对象的修改器菜单里选表情，选第一项复位。隐藏大纲中的 **02 · 外装与鞋饰**，可以直接查看衣内人台和运动打底。

工程旁的 `turnaround.png`、`portrait.png`、`expressions.png` 是自动拼板；单张原片在 `renders/`。要手改模型，请先将工程另存到生成目录以外，以免下次构建覆盖。

## 四个角色

![Example、DeepSeek、Gemini、Claude 四个角色的全身渲染](docs/images/lineup.jpg)

|角色与源码|适合从这里看起|
|---|---|
|[Example](example/character.py)|短发、日常装和基础人台，也是新角色的起点。|
|[DeepSeek](deepseek/character.py)|蓝宝石虹膜、柔和眼唇、渐变长卷、绣纹裙装和可动双鳍鲸尾。|
|[Gemini](gemini/character.py)|玫瑰与金色异瞳、双马尾、猫耳和多层星纹衣片。|
|[Claude](claude/character.py)|琥珀色细长眼、分束睫毛、编发、花饰披肩和双层长裙。|

**正脸与 45°。** 眼球、角膜、眼睑、下眼线、睫束、口腔、牙和舌都是可检查的几何部件。转到斜侧面，可以看到鼻尖折角与影线、内收侧颜唇颌、立体虹膜深度，以及前额刘海自然柔透双眉的效果。

![三位角色的正脸与四十五度斜颜，上排正脸、下排斜侧](docs/images/portraits.jpg)

**每位角色有 23 个原生表情。** 下图按角色各选八个。完整表情板会额外拍第 24 格，用来检查能否回到首项。

![三套角色的表情精选，包含正常睁闭眼、说话、视线和情绪](docs/images/expressions.jpg)

## 调整体型

同一套人台可以改变身高、头身、肩宽、颈长、眼距和腰线。下面是 Example 在同一相机下生成的六套预设，保留真实身高差。

![六套公模预设，依次为 petite、soft、tall、hourglass、pear、athletic](docs/images/presets.jpg)

```powershell
py -3.13 main.py build example --matrix styles
py -3.13 main.py build deepseek --preset soft --eye-size 0.98 --shoulder-width -0.2
```

临时试版用命令行，长期设计改角色入口的 `BODY = Params(...)`。**显式参数优先于预设，预设优先于角色默认值。** 参数在构建时生效；打开工程后操作的是 Blender 原生网格、骨骼和形态键。详见[量体参数](common/controls.py)和[配方说明](docs/M9_RECIPES.md)。

## 工作流

```text
共享人台 + 角色配方 → 装配网格、衣发与骨架 → 可编辑 .blend → 禁脚本重开 → 多视角与表情复验

main.py                 命令行入口
common/                 人体、眼口、制版、材质、绑定与摄影
<角色>/character.py     该角色的量体、造型参数与装配顺序
<角色>/parts/           发束、服装、饰品等独有部件
tools/                  量图、检查与辅助工具
docs/                   制作方法、插图与授权说明
```

|想做什么|在仓库根目录运行|
|---|---|
|列出角色|`python main.py list`|
|只看本次构建参数和输出路径|`python main.py build claude --dry-run`|
|检查服装和打底|`python main.py build gemini --inside`|
|检查无发头颈|`python main.py build example --bald-head`|
|以 Example 为起点建新包|`python main.py new my_role`|
|检查源码边界|`python tools/purity_audit.py --mode all --root . --out .build/audit`|

上表的 `python` 指已安装命令行依赖的解释器。新包需要自己的 Blender 依赖目录。想了解具体实现，可按任务进入：

- [从实拍定位到代码、复拍衣内与头颈](docs/PRODUCTION.md)
- [从立绘量取参数与定位部件](docs/M10_COMPONENTS.md)
- [长卷、钟裙、拼袖与面料](docs/M12_WAVES_AND_CLOTH.md)
- [Claude 披肩与衣装参考](docs/second_profile_notes.md)
- [立绘到角色的完整流程](docs/WORKFLOW_FOR_WEAK_LLMS.md)

## 许可与署名

代码和说明文字采用 [MIT 许可](LICENSE)，保留 **Cong0707 (ModelGenerator Contributors)** 与上游 **DICE-LAB** 署名。

角色形象、参考画与生成资产不随代码授予 MIT 权利。首页插图均来自本项目生成的工程渲染。模型、贴图及渲染中项目有权授权的部分按 **CC BY-NC-SA 4.0** 使用：署名 **Cong0707 (ModelGenerator)**，保留适用的原作者与上游声明，非商业使用，改编分享须采用相同许可。具体作者、来源及第三方权利见[署名与使用边界](docs/NOTICE.md)。
