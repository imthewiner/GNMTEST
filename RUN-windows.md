# 在 EIGHTANT（Windows）上跑 GNM

本机实测跑通的三条路径：① 单张照片 → GNM Head 拟合 → 网格叠加图；② Head 形状模型 → OBJ + 渲染图；③ Body 形状模型 → OBJ + 渲染图。

**本项目快照仓库**：<https://github.com/imthewiner/GNMTEST>（`main` 分支，单一提交，含 `webcam_demo/` 与本地化的 `docs/`；
证书私钥 `cert.pem/key.pem/cert.pfx` 已在 `.gitignore` 里排除，仓库是 **public**）。
在另一台机器上拉下来后，改 `gnm-env.ps1` 里的 Python/cache 路径即可复跑。

## 手动打开（双击即用）

- **入口**：`C:\002data\002gitdata\gnm`（GitHub google/gnm 克隆，已验证 HEAD `69a73d4`）
- **双击 `启动-GNM.bat`** → 弹出已配好全部环境变量的 PowerShell 窗口，工作目录就是仓库根，直接敲命令即可。
  等价手动：任意 PowerShell 里 `cd C:\002data\002gitdata\gnm` 然后 `. .\gnm-env.ps1`。
- **Python 解释器**：`D:\000data\002amdyData\000gitData\gnm-env\python312\python.exe`（3.12.10，已 `pip install -e .[all]`）
- **官方交互 notebook**：`gnm\shape\demos\gnm_head_demo.ipynb`、`semantic_gnm_demo.ipynb`（环境里已装 jupyterlab，载入环境后 `jupyter lab` 打开）

## 环境（关键变量，`gnm-env.ps1` 已全设好）

| 项 | 值 |
| --- | --- |
| shape 缓存 | `D:\...\gnm-env\cache`（`gnm_head.npz` 53MB / `gnm_body.npz` 79MB，已下好） |
| prediction 缓存 | `D:\...\gnm-env\cache\pred2`（GLR edge_xxs 33MB + GMR vit_large 1.87GB） |
| LLVM | `D:\...\gnm-env\llvm-c\LLVM-C.dll`（conda-forge libllvm-c19 19.1.7 + zlib/zstd DLL） |
| 渲染 | `llvm_ad_rgb`（CPU）；`cuda_ad_rgb` 需 CUDA/OptiX，本机暂不可用 |

## 1. Head 测试（形状模型）

```powershell
cd C:\002data\002gitdata\gnm
. .\gnm-env.ps1
& $GNMPY .\manual_test.py --what head
```

产物：`output\head_template.obj`（17,821 顶点，可直接拖进 Blender / MeshLab / 3D 查看器）、`output\head_demo.png`（Mitsuba CPU 渲染，身份分量取 0.6σ 随机 + 头部关节侧转 12°）。

## 2. Body 测试（形状模型）

```powershell
& $GNMPY .\manual_test.py --what body
```

产物：`output\body_template.obj`（37,105 顶点 / 74,000 三角面，含全身皮肤、手、眼、牙、舌）、`output\body_demo.png`。
用的是 README 的采样方式：骨架比例走 `z @ gnm.skeletal_pca_mapping`（相关 61 维），body/face/hand 残差各 0.8σ，所以出来不是死板的 A-pose 模板。

一次跑两个：`& $GNMPY .\manual_test.py --what both`

## 4. 前端页面（浏览器里拖参数 / 摄像头实时驱动）

仓库本身**没有**摄像头前端；现在有两套可用的网页：

| 页面 | 地址 | 能做什么 |
| --- | --- | --- |
| 官方 Head 交互页（3D Demo） | `http://127.0.0.1:8772/head/index.html#sec5` | 身份/表情/姿态滑杆、Edgeflow/Wireframe/Solid/X-Ray/Cutaway、剖切看眼球牙齿舌头 |
| 官方 Body 交互页（3D Demo） | `http://127.0.0.1:8772/body/index.html#sec4` | 骨架比例 61 维、body/head/hand 残差、表情、88 关节姿态（A-Pose/T-Pose/Wave/Stride） |
| 自研摄像头实时 Demo | `http://127.0.0.1:8771/` | 浏览器采集摄像头 → 本机 CPU 跑 GLR+GMR → 实时驱动 GNM Head 网格，另叠加 yaw/pitch/roll/表情滑杆 |

> **默认行为 = 初版基线（第一次跑通摄像头同步的那一版）**：每帧都做人脸检测 + 只发脸部方块 +
> 顶点直接替换（`(x,-y,-z)` 翻正）+ 姿态不做任何平滑/限幅 + 体型逐帧直传。
> 想回到「稳定版」用的是 URL 开关，不改默认：
>
> | 开关 | 作用 |
> | --- | --- |
> | `?v2=1` | 一键开启全部稳定项（ROI 锁定 + 身份锁定 + 朝向规范化 + 顶点插值），即上一轮调的那套 |
> | `?roi=1` | 只锁 ROI（裁剪框尺度恒定、中心慢跟随） |
> | `?smooth=0.45&idlock=30` | 只开服务端姿态低通 + 单帧限幅 + 身份锁死 |
> | `?canon=1` | 只做朝向规范化（用 68 点判定倒置则绕 X 翻 180°） |
> | `?interp=1` | 只做前端顶点插值（rAF 里按 τ=0.09s 过渡） |
> | `?fast=1` | 每 3 帧跳过 2 次人脸检测（省 ~80ms，要求提交尺寸恒定） |
> | `?crop=0` | 改发整帧（默认裁脸） |
> | `?sm=0.85` | 前端姿态补缝平滑（默认无） |
>
> 实测（同一张样例图连发）：默认路径 `flip180` 不出现、往返 **222ms（约 4.5fps）**；`?v2=1` 时
> `flip180=true`、yaw 与默认差 5.5°（差别来自 ROI 取景变化）。

**一键启动**：双击 `启动-WebDemo.bat`（会起 8772 静态服务 + 8771 推理服务，并打开摄像头 Demo）。

手动起：

```powershell
# 官方交互页（静态）
& $GNMPY -m http.server 8772 --bind 127.0.0.1 --directory C:\002data\002gitdata\gnm\docs
# 摄像头实时 Demo（会加载 gnm head + GLR edge_xxs + GMR vit_large，约 2-10 秒）
& $GNMPY C:\002data\002gitdata\gnm\webcam_demo\server.py
```

说明：官方页面原本从 jsDelivr CDN 引 three.js、且 `docs/head/assets/model/gnm_data.js`（6.6MB）与 `docs/body/assets/model/gnm_body_data.js`（15MB）不在 git 里，本机已补成本地文件（`docs/vendor/three.min.js`、`docs/vendor/OrbitControls.js`），因此完全离线可用。

摄像头 Demo 的接口：`GET /api/topology`（三角面）、`POST /api/frame`（JPEG 字节 → 参数 + float32 顶点）、`POST /api/params`（改参数重算）、`GET /api/sample?i=N`（用内置样例图，无需摄像头验收）。单帧耗时实测（**8 线程**，`GNM_THREADS=8`）：GLR 约 0.08s + GMR vit_large 约 0.20s + GNM 前向 3ms ≈ **0.30s/帧（约 3 fps）**，浏览器端上一帧返回就立刻发下一帧。注意 LiteRT 默认单线程跑 GMR 要 0.79s（约 1 fps），性能差异全在线程数；`GNM_THREADS` 环境变量可覆盖，实测 8 最优（16 反而变慢）。

### 摄像头打不开怎么办（本机实测）

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `Could not start video source` / `NotReadableError` | 本机**没有物理摄像头**（`Get-PnpDevice` 无 Camera 类设备），Chrome 只枚举到 **OBS Virtual Camera**，而 OBS 没在推流 | 接 USB 摄像头；或用手机当摄像头（OBS+手机 App / Iriun / Camo，**先启动推流**再点按钮）；页面下拉框可手动换设备 |
| 页面全黑、按钮没反应 | 用 `file:///...` 双击打开的 | 必须用 `http://127.0.0.1:8771/`（`file://` 下浏览器禁摄像头、也连不到 API；页面会显示红框提示） |
| 没摄像头也想看效果 | —— | 点「**没有摄像头？用本地视频/图片当输入**」，选 mp4/图片，走同一条推理链路（实测图片源 939ms 出网格） |

页面已内置诊断：点「开启摄像头」失败时会列出枚举到的设备名并给建议；虚拟摄像头（OBS/Virtual）会被排到最后再试。

### 局域网访问（用有摄像头的另一台电脑测）

服务已改为 **HTTPS + 监听 0.0.0.0**，因为浏览器只在「安全上下文」才允许 `getUserMedia`：`http://192.168.x.x` 不是安全上下文，摄像头会被直接拦掉；`https://` 即使是自签名证书，点过「继续前往」后就算安全上下文。

```powershell
# 默认就是 https + 0.0.0.0:8771（证书 webcam_demo/cert.pem + key.pem，自签名，含 IP SAN）
& $GNMPY C:\002data\002gitdata\gnm\webcam_demo\server.py
# 强制明文（局域网只能看页面/样例，摄像头会被浏览器禁）
& $GNMPY C:\002data\002gitdata\gnm\webcam_demo\server.py --http --port 8771
```

| 从哪访问 | 地址 |
| --- | --- |
| 本机 | `https://127.0.0.1:8771/` |
| 同一 Wi-Fi 的另一台电脑 | `https://192.168.0.123:8771/` |
| Tailscale 内网设备 | `https://100.66.22.72:8771/` |

另一台电脑首次打开：`高级 → 继续前往 192.168.0.123（不安全）`，然后允许摄像头权限即可。

证书重签（换 IP/主机名时）：`cert.pfx` + `cert.pem`/`key.pem` 同目录，用 PowerShell `CertificateRequest` 生成带 SAN 的自签名证书再转 PEM（`cryptography` 的 `pkcs12.load_key_and_certificates`）。

防火墙：本机曾有针对 `D:\...\gnm-env\python312\python.exe` 的**入站 Block** 规则（很可能是首次监听时点了“取消”），已删除；若换端口/换解释器后局域网又连不上，检查
`Get-NetFirewallRule -Direction Inbound | ? Action -eq Block` 里是否有该 python 路径。

## 3. 单图拟合（prediction，真实照片 → 3D 头）

```powershell
.\gnm-fit.ps1 -Image <照片路径> -Out C:\temp\gnm_out\fit.png
```

产物示例：`output\fit_demo_image04.png`、`output\fit_demo_image02.png`（内置样例 `single_image/image_01..04.jpg`，2000 步拟合 final loss 0.159，约 2.5 分钟）。

## 已踩过的坑（都是本机实测）

1. **`FileNotFoundError: Could not download ... WinError 10060`**
   豆包运行时给进程注入了 `NO_PROXY=huggingface.co,www.huggingface.co,*.huggingface.co,hf-mirror.com`，Python `urllib` 因此绕开 Clash 直连 → 超时。跑前必须 `$env:NO_PROXY=''; $env:no_proxy=''`。

2. **`PermissionError: [WinError 5] ... edge_xxs -> .edge_xxs.old.*`**
   `cache\prediction\v4_0\landmarks\head\edge_xxs`、`gmr\head\vit_large` 是早前用管理员身份生成的目录，普通用户 ACL 读不了、也改不了名。改用新的 `cache\pred2` 目录绕开（不要硬删别人的目录）。

3. **GMR 模型 1.87GB 下载极慢/卡住**
   官方 CDN 单流只有 0.1–0.7MB/s 且会断；走 `hf-mirror.com` + 代理可到 1.3–2.5MB/s。用可续传循环拉：`curl -L --noproxy "" -x http://127.0.0.1:7890 -C -`，直到字节数等于 1872660656。放到 `pred2\v4_0\gmr\head\vit_large\model.tflite` 后，加载器识别为已就绪直接跳过下载。
   （并行分段下载在本机沙箱网络下全部 0 字节，只能单流。）

4. **渲染崩：`jit_optix_check(): OPTIX_ERROR_LIBRARY_NOT_FOUND` / `CUDA could not be loaded`**
   本机有 RTX 5090，但驱动侧 CUDA/OptiX 用户态组件不可用，`cuda_ad_rgb` 必崩。改用 CPU `llvm_ad_rgb`。

5. **`jitc_llvm_init(): LLVM API initialization failed`**
   PyPI 的 drjit/mitsuba 不自带 `LLVM-C.dll`。装 conda-forge `libllvm-c19` 的 DLL 到 `gnm-env\llvm-c`，同目录补 `zlib.dll`（已复制成 `zlib1.dll`）与 `zstd.dll`/`libzstd.dll`，再设 `DRJIT_LIBLLVM_PATH` 并把目录加进 `PATH`。

6. **`manual_test.py` 里 mi.Mesh 构造报 TypeError / 场景报 “Only one environment emitter”**
   新版 mitsuba 的 `mi.Mesh` 只接受 drjit 张量签名；改成先导出临时 OBJ 用 `obj` 插件载入。场景里 `constant` 属于环境光，只能有一个，改成一个环境光 + 两个点光源。

## 已知限制

- 渲染只能走 CPU（GPU 需补 CUDA + OptiX），720×960 / 32spp 一张约 20–60 秒。
- 视频样例（`fit_gnm_to_video` / `run_gmr_on_video`）走 mediapy，需要 `ffmpeg` 在 PATH；本机尚未装，未验证。
- `manual_test.py` 生成的 OBJ 不带材质/UV 贴图，只是几何；要看纹理需走 `gnm.shape.textures` + UDIM 流程。

## 全身（BODY）模式与更快的推帧路径

- 页面左上角 **头部（摄像头） / 全身（关节滑杆）** 两个按钮切换。全身走 `GET /api/topology?variant=body`、`GET /api/body/skeleton`、`POST /api/body/params`，模型按需加载（首次约 3–5s）：**37,105 顶点 / 74,000 三角面 / 64 关节**，页面挑 12 个主要关节 × 3 轴滑杆。
- **Google 只发布了 head 的 GLR/GMR**，没有身体位姿回归模型，所以全身只能靠关节参数驱动，摄像头不参与（`gnm/prediction/models/catalog.py` 里只有 HEAD 条目）。
- 推帧再提速：`/api/frame?detect=0` 跳过人脸检测、复用上一次的人脸框；前端有人脸框时按此发帧（每 6 帧强制检测一次校正漂移），并且只发脸部方块（`?crop=0` 可回退整帧），姿态用最近两帧角速度做阻尼外推。
- 实测（同一台机器，8 线程）：

| 路径 | 单帧耗时 | 帧率 |
| --- | --- | --- |
| 整帧 + 检测（旧） | 0.94s | ~1 fps |
| 8 线程 + 无间隔推帧 | 0.30s | ~3 fps |
| `detect=0` + 脸部裁剪 + HTTP/1.1 保活 | **0.18–0.20s** | **~5.4 fps** |
### 为什么一定要 HTTP/1.1 保活
`Handler.protocol_version` 原是 HTTP/1.0 —— 每次响应后连接即关闭，浏览器**每帧都要重新做一次 TCP + TLS 握手**（自签证书下约 60–100ms）。改成 `HTTP/1.1` + `Content-Length` 保活后，整帧+检测从 300–330ms 降到约 227ms，裁剪路径约 185ms。若你测到「没变快」，先看浏览器 Network 面板里每帧是不是都带一次新的 TLS 握手。

### 自测（不用摄像头）
页面新增 **「自测帧率（30 帧）」** 按钮：下载一张样例图后连发 30 次 `/api/frame`，直接在状态栏报首帧/均值/中位/最快/最慢与 fps，用来区分「服务端慢」还是「摄像头/浏览器慢」。
## 3D 角色素材预览页（换模型实验用）

素材在 `webcam_demo/avatars/`，清单见 `avatars/README.md` 与 `avatars/manifest.json`。
服务已加两条路由：`/avatar_preview`（预览页）、`/avatars/*`（素材静态目录）。

- `https://127.0.0.1:8771/avatar_preview` 或 `http://<本机IP>:8780/avatar_preview`
- `?m=RobotExpressive.glb` 指定模型；`&spin=0` 关自动旋转；`&morph=Surprised:1` 直接拉表情
- 页面显示网格/顶点/骨骼/morph 通道/动画/加载耗时，底部自动生成 morph 滑杆
- 「像素自检」按钮读 `gl.readPixels`，给非背景像素占比、三角形数、draw call 数，用于证明不是白屏

依赖：`docs/vendor/GLTFLoader.js`（r134 版，配 `three.min.js` r134，走已有 `/vendor/*` 路由）。
注意：裸 GLTFLoader 只保证几何 + morph 能显示，VRM 的 MToon 材质会退化成 Standard，头发/裙摆物理不生效。

## 摄像头驱动 3D 角色（/vrm）

页面：`/vrm`（如 `https://192.168.0.123:8771/vrm`；预览可用 `http://<IP>:8780/vrm`，但摄像头必须 https/localhost）。
链路：浏览器取帧 → `POST /api/frame?l68=1&verts=0`（只回参数 + 68 点稀疏关键点，不回 214KB 顶点） →
头部姿态重定向到 VRM 的 head/neck 骨骼，68 点算出的睁眼/张嘴/嘴角重定向到 VRM 表情 preset。

服务端新增：
- `/api/frame?...&l68=1` 在 meta 里加 `l68`（68×3 扁平数组，iBUG 语义：36-41/42-47 眼、48-67 嘴、27-35 鼻、0-16 下颌）
- `/api/frame?...&verts=0` 不回顶点，单帧响应从 ~215KB 降到 ~17KB
- `l68` 由 `gnm_landmarks.load_landmarks(HEAD_SPARSE_68)` 的索引+权重对顶点加权得到
- 坑：`np.einsum('nk,nkw->nw', W, v[IDX])`，写成 `nwk` 会把坐标轴当权重轴求和，输出变成 x≈y≈z 的垃圾值

前端（`webcam_demo/vrm.html`）能力：
- VRM 0.x / 1.0 骨骼按 humanoid 映射（three-vrm-girl 命中 54 根，head→`J_Bip_C_Head`）
- 表情按 VRM 扩展里的 preset → (mesh, morphIndex, weight) 绑定，girl 命中 14 个 preset
- 中性校准：前 30 帧取中位数当基线，否则救人脸大小变化会被误当成表情
- T-pose 自动放成垂手（`?arms=0` 关，角度可调 `?arms=60`）
- VRM 0.x 面向 -Z，相机默认放到 -Z 一侧才看得到正脸

URL 参数：`?m=角色文件`、`?still=1&yaw=..&pitch=..&roll=..&blink=..&mouth=..&joy=..`（无人值守截图验收）、
`?sy=-1` / `?sp=-1` / `?sr=-1` 翻转头部的 yaw/pitch/roll 方向、`?arms=0` 关垂手。

已知边界：GNM 只有头部位姿模型，**没有肢体动作**，所以身体是静态站姿 + 手垂着；要动手动脚得另上
pose 估计（MediaPipe Pose / RTMPose）再映射到手臂腿骨，不在这条链路里。

**症状 C：首页/头部页的网格是一团“蘑菇帽/麻花”，根本看不出是脸。**
根因：前端 `applyVertices()` 里那句老注释错了。GNM 头部模板**本来就是头顶 +y、脸朝 +z**（实测模板 bbox
y 0.07→0.41，头顶在高位），旧代码却做了 `(x, -y, -z)`，把 y 翻反 → 整个头上下颠倒扣在屏幕上。
修法：头部顶点**不再翻转**，原样交给 three.js（`if (MODE !== 'body') {}` 保留分支给未来用）。
验收截图：`output/head_page_final.png`（正立、正面、整头入画）。

**顺带修的三处**
1. 首帧前不再把三角面索引挂到空 position 上（否则索引指向不存在的顶点，屏幕上会先出现一团乱拉的怪物）。
2. 表情默认强度从 1.0× 调到 **0.5×**（预测出来的表情参数偏夸张，1.0× 会笑到露牙床）。
3. `/vrm` 的 blink 表情**做 0/1 吸附**（这个模型的 blink morph 在 0.3~0.7 之间会把眼睑拉出一块白斑），
   mouth/joy/sad 仍是连续值。

## 稳定性修复（脸部扭曲 / 人不动模型乱变 / 闪帧）

**症状 A：`/vrm` 角色脸部被拧成一团。** 根因：VRM 0.x 的 `bindMatrix`/morph bind weight 是**百分数（统一 100）**，
旧代码当倍数用 → `influence = weight × 用户值` 被放大 100 倍 → 顶点被推爆。
修法：`vrm.html` 里加 `normW(w) => w > 1.5 ? w / 100 : w`，所有 morph influence 先过一遍。
验收截图：`output/vrmfix_expr.png`（闭眼 + 张嘴笑，形状正常，不再是麻花脸）。

**症状 B：摄像头里人几乎不动，模型却在不停换朝向/胖瘦/左右摇、闪帧。** 两个根因，都已修：
1. **逐帧裁剪脸部方块**（第二轮提速引入的回归）：裁一刀等于每帧换一个"相机"，实测同一张图
   裁剪后 identity 范数 97.29 → 28.43、换裁剪尺度 yaw 从 −15.14° 跳到 −1.77°（13.4° 突跳）。
   修法：前端默认**不裁剪**，整帧等比缩放到长边 384（`?fw=` 可调），提交尺寸恒定；
   想开老路用 `?crop=1`。
2. **identity（胖瘦/脸宽）不能逐帧加权平均**：单图拟合在正脸附近有左右/胖瘦二解，两个反向解相加会
   互相抵消——实测 |I| 从 97.95 一路塌到 19.15，网格直接变成"大众脸"然后在抖。
   修法：`server.py` 的 `_stabilize()` 默认**只认第一帧的体型并锁死**（`?idlock=0` 才逐帧更新）；
   第一帧不做混合（否则会从零体型长到真实体型，看起来就是在变胖）。
   姿态：低通 `a_rot = smooth + 0.1`（默认 0.45 → 0.55）+ 单帧限幅 ±0.12 rad（≈6.9°）。

**换人/换机位后体型没跟上**：点首页「重锁身份」按钮，或 `GET /api/reset`、`/api/frame?relock=1`，
重新采第一帧体型。`/api/health` 里的 `id_lock` 表示当前是否已锁定。

**前端双重平滑**：服务端已经低通一层，前端这层只补缝——首页 `?sm=0.85`（默认）、`/vrm` 平滑滑杆默认 0.8。
两边都调小会明显发肉发迟钝。

实测（`C:\temp\gnm_out\verify_lock.py`、`verify_jitter.py`，合成"同一人轻微晃动"±2% 平移 / ±5% 缩放 30 帧）：

| 指标 | 修前 | 修后 |
|---|---|---|
| identity 极差（胖瘦漂移） | 80.08 | **0.00**（首帧后完全锁死） |
| identity 收敛塌陷 | 97.95 → 19.15 | 无（首帧即定） |
| yaw 相邻帧抖动 σ | 2.62° | **1.98°** |
| 单帧最大姿态跳变 | 12°（无平滑时更大） | ≤ 6.9°（限幅） |
| 单帧响应 | — | ~17KB / 200ms 级 |

## 第五轮：把「自己转 / 倒过来 / 一秒一跳」从根上掐掉

**症状 C：头会自己转方向，甚至整颗头倒扣过来（"蘑菇帽"）。** 两个根因：

1. **服务端每帧按检测框重裁 ROI**（`roi_from_box(box)`）：检测框逐帧抖动 = 每帧换一台"相机"，
   模型看到不同取景就自己改朝向/体型。修法：`stable_roi_box()` 把 ROI **锁成固定边长的正方形**，
   中心按 30% 慢跟随，尺度只在偏离 ±20% 外才半步调整；`/api/reset`、`?relock=1` 会重置锁定。
2. **预测的全局朝向（`rotations[0]` 颈部）在正脸附近有 180° 二义性**：同一张正脸照片，网络时而
   给 0°、时而给 ~169°，于是同一颗头会突然倒过来。修法：`head_canonical()` 用 68 关键点做物性
   判定（**眼睛必须在嘴上方**），判定倒置就整体绕 X 轴翻 180°（y、z 取反，形状不变）。
   实测倒置帧 `eye_y −0.011 < mouth_y +0.068` → 翻后 `eye_y +0.025 > mouth_y −0.055`。
   `/api/frame`、`/api/sample`、`/api/params` 三条路径都已接上，meta 里多了 `flip180`。

**症状 D：画面"一秒跳一帧"。** 推理只有 4fps 左右，几何和姿态如果只在返回时一次性更新，
观感就是硬跳。修法：
- 首页 `index.html`：新增 `vtxLoop()`，对 17,821 个顶点在 rAF 里按时间常数 τ=0.09s 向新目标插值
  （法线隔帧算，省一半 CPU）→ 网格连续滑动。
- `/vrm` 页：`update(dt)` 从"每渲染帧固定比例"改为**时间常数指数平滑**（`τ = 0.06 + (1−smooth)×0.6`），
  推理间隔内也能连续过渡，不再是一跳一跳。

复测（`C:\temp\gnm_out\verify_roi.py`，请求 8780，同一张图连发 20 帧）：
yaw/pitch/roll 极差 **0.000°**、`|I|` 恒 81.20、往返 **246ms（约 4.1fps）**、响应 17.5KB；
模拟人轻微晃动（±2% 平移 / ±5% 缩放）yaw 极差 7.75°（这是"人真的动了"的正常响应）。
