# avatars/ — 3D 角色素材（用于「换任意 3D 模型」的实验件）

这些文件不是 GNM 的网格（GNM 是固定拓扑：HEAD 17,821 顶点 / BODY 37,105 顶点），
它们是**独立角色**，只能通过「骨骼 + 表情重定向」被 GNM 参数驱动。
下面每个数字都是本机解析文件后得到的，不是估算。

| 文件 | 类型 | 顶点 | 骨骼 | 表情通道（运行时实测） | 适合用来干什么 |
|---|---|---|---|---|---|
| `RobotExpressive.glb` | glTF | 7,214 | 43 | 9（Angry / Surprised / Sad × 3 个头部网格） | **最快冒烟**：43 根骨骼能验头/脊柱/肩肘旋转，3 个 morph 能验表情通道是否真驱动几何；自带 14 段动画 |
| `VRM1_Constraint_Twist_Sample.vrm` | VRM 1.0 | 24,951 | 137 | 399（含 18 个标准 preset） | **首选重定向目标**：表情是 VRM 1.0 规范名（happy/angry/sad/relaxed/surprised/blink/blinkLeft/blinkRight/aa/ih/ou/ee/oh/lookUp/Down/Left/Right），映射表可照规范写死 |
| `three-vrm-girl.vrm` | VRM 0.x | 76,159 | 114 | 345（neutral/a/i/u/e/o/blink/blink_l/blink_r/angry/fun/joy/sorrow/look…） | **看视觉效果**的参考人形，但顶点最重、命名是 0.x 老规范 |
| `AnimatedMorphCube.glb` | glTF | 24 | 0 | 2 | 只用来排除「加载器/渲染管线坏了」的可能，不是角色 |
| `canonical_face_model.obj` | OBJ | 468 | 0 | 0 | 不是角色。MediaPipe 468 点参考脸，做表情映射时核对关键点索引 |

## 怎么打开看

服务起来后访问（本机或局域网同一台服务）：

- `https://127.0.0.1:8771/avatar_preview` — 预览页，左边下拉选模型，底下自动列出所有 morph 通道给滑杆
- `https://192.168.0.123:8771/avatar_preview?m=RobotExpressive.glb` — 直接指定模型
- `http://<本机IP>:8780/avatar_preview` — 明文备用端口（同一进程，只在不需要摄像头的浏览器上预览用）

预览页会显示：网格数 / 蒙皮数 / 顶点数 / 骨骼数 / morph 通道数 / 动画段数 / 加载耗时，
这一步就是「这个模型能不能被我们的管线吃进去」的第一道验收。

页面还带三个无人值守用的 URL 参数，方便截图回归、也方便以后接自动化：

- `&spin=0` — 关掉自动旋转，固定机位（对比表情前后才公平）
- `&morph=Surprised:1` — 加载完直接把匹配到的 morph 通道拉满，可逗号分隔多个，如 `&morph=Angry:1,Sad:0.5`
- 「像素自检」按钮 — 读 `gl.readPixels` 算非背景像素占比 / 三角形数 / draw call 数，用来证明「不是白屏，确实画出来了」

已实测（Edge headless + SwiftShader，`output/avatar_*.png`）：机器人在 `&spin=0` 下
中性 vs `morph=Surprised:1` 的眼睛开合、头部俯仰明显不同 → morph 通道确实驱动了几何。

## 关键结论（先说清楚，别期待错）

1. 这 5 个文件里**没有一个带 ARKit 那套 52 个 blendshape**（`eyeBlinkLeft`、`mouthSmileLeft`…）。
   实测 ARKit 名命中数全是 0。原因是 ARKit 命名基本只出现在 Ready Player Me / iPhone ARKit 生态的模型上，
   而 `models.readyplayer.me` 在本机走代理和直连都 SSL 建连失败，本轮没取到。
2. VRM 的表情是**语义级**的（happy / angry / sad / surprised / blink / 口型 aa-oh），
   颗粒度比 ARKit 粗：没有左右眼独立 squint、没有单独的上唇/下唇。
   所以 GNM 383 维表情要驱动 VRM，只能做**降维映射**（把 383 维投影到 6~10 个语义通道），
   做不到 ARKit 那种逐块肌肉还原。要更细就得换成 ARKit 52 的角色。
3. GNM 只有 4 个关节（头模型），BODY 有 64 个关节，但**没有手/手指、没有脚趾的精细骨骼**，
   所以驱动到角色时，手指只能保持静止或做固定姿势。
4. `.vrm` 建议直接用 `three-vrm` 加载（`@pixiv/three-vrm`，能解析 VRM 扩展、MToon 材质、springBone）。
   本仓库预览页用的是 r134 的裸 `GLTFLoader`，**只保证几何 + morph 能显示**，
   MToon 材质会退化成 Standard 材质、头发/裙摆的物理摆动不会生效 —— 这是预览页的已知限制，不是文件问题。

## 想换成自己的模型，需要满足

- 格式：`.glb` / `.gltf`（首选）或 `.vrm`
- 必须有 **humanoid 骨骼**，且骨骼命名能被映射（hips / spine / neck / head / shoulder / elbow / wrist / knee…）
- 必须有 **morph target（blendshape）** 才能做表情；只有骨骼没有 blendshape 的模型只能做头/身体的朝向跟随
- 放进这个目录后，在 `manifest.json` 的 `models` 数组里加一条，预览页下拉就会自动出现

## 素材来源与许可

- `RobotExpressive.glb`：three.js r134 `examples/models/gltf/RobotExpressive`（MIT 示例资源）
- `VRM1_Constraint_Twist_Sample.vrm`：pixiv/three-vrm `dev` 分支 `packages/three-vrm/examples/models`
- `three-vrm-girl.vrm`：pixiv/three-vrm `v0.6.11` 标签同名路径
- `AnimatedMorphCube.glb`：Khronos glTF-Sample-Models
- `canonical_face_model.obj`：google-ai-edge/mediapipe `modules/face_geometry/data`（Apache-2.0）

两个 VRM 都是开源库自带的**测试样例**，仅限本地实验用，不要当成可商用的角色素材对外发布。

## 摄像头驱动角色：/vrm 页面

`/vrm?m=three-vrm-girl.vrm` 就是拿这里的第一/第二个 VRM 当目标角色的实测页面：
头部姿态 → head/neck 骨骼，睁眼/张嘴/嘴角 → VRM 表情 preset。细节见 `RUN-windows.md` 的
「摄像头驱动 3D 角色（/vrm）」一节。

要点：ARKit 52 通道没有的模型，表情只能做语义级降维（blink / a / joy / sorrow），
这也是为什么 girl 的 14 个 preset 就够用——GNM 也拿不出比这更细的语义。
