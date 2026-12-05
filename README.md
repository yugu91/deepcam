# DeepCam - 远程 GPU 实时换脸服务 + Windows 虚拟摄像头客户端

## 目录结构

```
deepcam/
├── server/
│   ├── server.py           # FastAPI 控制 API (:8000)
│   ├── swap_worker.py      # GPU 换脸 + NVENC 推流引擎
│   ├── mediamtx.yml        # MediaMTX 配置 (RTSP :8554 / RTMP :1935 / SRT :8890)
│   ├── docker-compose.yml  # MediaMTX Docker 容器编排
│   ├── requirements.txt    # 服务端额外 Python 依赖
│   └── start_service.sh    # 服务端前台启动脚本
├── windows_client/
│   ├── face_swap_client.py # Windows GUI 客户端（选人图/推流/虚拟摄像头/OBS 地址）
│   ├── pull_vcam.py        # 命令行拉流转 Windows 虚拟摄像头
│   ├── requirements.txt    # Windows 客户端依赖
│   ├── start_client.bat    # Windows 一键启动脚本
│   └── README.md           # Windows 端安装与使用指南
├── avatar/                 # 数字人（Mac Studio），见下文
├── deploy.sh               # 一键部署换脸服务到 GPU 服务器
├── deploy_avatar.sh        # 一键部署数字人服务到 Mac Studio
└── deploy.env.example      # 部署目标模板，复制为 deploy.env（不提交）后填写
```

## 快速部署与使用

1. **部署/更新服务端**（在 Mac 执行）：
   ```bash
   cp deploy.env.example deploy.env   # 首次：填入服务器 SSH 地址
   bash deploy.sh
   ```
2. **下载 Windows 客户端**：
   在 Windows 浏览器打开 `http://<服务器IP>:8000/api/client.zip` 下载解压，双击 `start_client.bat`。
3. **OBS 拉流地址**（点击 Start 后即可拉流）：
   - RTSP（最低延迟）：`rtsp://<服务器IP>:8554/out`
   - RTMP（通用兼容）：`rtmp://<服务器IP>:1935/out`
   - SRT（抗抖动）：`srt://<服务器IP>:8890?streamid=read:out`

---

# DeepCam Avatar — 数字人实时直播

用摄像头里你本人的头部姿态、表情和嘴型，实时驱动一张数字人照片（LivePortrait），在 Mac Studio（Apple Silicon）本地运行，
输出到 OBS 虚拟摄像头或 RTMP，用于 TikTok 直播。声音用你自己的麦克风（在 OBS 里加音频源）。
上面的远程 GPU 换脸服务仍然保留，两者共用同一个 Windows 客户端（连哪台服务器就用哪种模式）。

```
avatar/
├── setup.sh            # 一次性安装：venv、LivePortrait（固定 commit）、模型权重
├── start_avatar.sh     # prepare / live / test 三个入口
├── prepare_avatar.py   # 照片裁成 9:16 胸像、放大到 1080x1920、测每张图的朝向 → manifest.json
├── engine.py           # 实时驱动引擎：人脸跟踪、相对姿态、平滑、限幅、多角度切换+交叉淡化
├── compositor.py       # 换背景：身体抠图离线算一次，头部区域每帧 RVM 抠图
├── sinks.py            # 预览窗口 / OBS 虚拟摄像头 / ffmpeg(VideoToolbox) 推流或存 mp4
├── live_avatar.py      # 命令行主程序（本机直接用）
├── avatar_server.py    # 服务模式：给远程客户端用的 API（:8000），协议和换脸服务器相同
├── service.sh          # 把 avatar_server + MediaMTX 注册为 launchd 服务
├── mediamtx.yml        # Mac 上 MediaMTX 的配置
├── bench_engine.py     # 逐阶段测速
├── GEMINI_ANGLES.md    # 生成多角度照片（支持 ~70° 转头）的提示词
└── assets/source/front.jpeg
```

## 使用
```bash
./avatar/setup.sh                                  # 首次
./avatar/start_avatar.sh prepare                   # 只有正脸：转头自动限制在 ±25°
./avatar/start_avatar.sh test me_talking.mp4       # 先用录好的视频离线测试 → out_test.mp4
./avatar/start_avatar.sh live                      # 实时：预览窗口 + OBS 虚拟摄像头
./avatar/start_avatar.sh live --bg assets/bg/room.jpg       # 换背景（图片/视频/'#00ff00' 绿幕）
./avatar/start_avatar.sh live --rtmp rtmp://127.0.0.1:1935/avatar   # 推到 MediaMTX
```
启动时正视摄像头、闭嘴，这一帧作为中性姿态；预览窗口按 `c` 重新校准，`+/-` 调头部动作幅度，`b` 开关背景，`q` 退出。

## 部署到 Mac Studio（服务模式，给 Windows 客户端远程使用）

Mac Studio 上**不用 Docker**：Docker 在 macOS 上跑在 Linux 虚拟机里，用不到 Apple GPU（MPS）和 CoreML，
LivePortrait 会慢很多。所有组件都原生运行，由 launchd 托管（登录后自动启动，进程退出会自动拉起）。

```
客户端摄像头 ──RTSP 推流──▶ MediaMTX :8554/in ──▶ avatar_server.py（LivePortrait）
    ──▶ MediaMTX :8554/out ──▶ 客户端虚拟摄像头 / OBS（RTSP / RTMP / SRT 拉流）
```

1. **Mac Studio 准备**：装好 Homebrew，`brew install python@3.11 ffmpeg`，
   并在「系统设置 → 通用 → 共享」里打开「远程登录」（部署脚本走 SSH）。
2. **在开发机上一键部署**：
   ```bash
   cp deploy.env.example deploy.env   # 首次：填 DEEPCAM_AVATAR_HOST=用户@Mac地址 和 SSH 密钥
   bash deploy_avatar.sh
   ```
   脚本依次：rsync 同步 `avatar/` 到 Mac 的 `~/deepcam/avatar`（不同步 venv、模型和生成文件）
   → 运行 `setup.sh`（venv、LivePortrait、约 500 MB 权重，已装过的会跳过）
   → 运行 `service.sh install`（用 Homebrew 装 MediaMTX，注册 launchd 服务，等 API 健康检查通过）。
   以后改了代码，再跑一次 `bash deploy_avatar.sh` 即可。
3. **默认数字人（可选）**：在 Mac 上 `cd ~/deepcam/avatar && ./start_avatar.sh prepare`，再 `./service.sh restart`，
   服务启动时会自动加载。不做也行：客户端连上后直接上传照片，但服务重启后不保留。多角度照片见 `GEMINI_ANGLES.md`。
4. **客户端连接**：客户端（`windows_client/`）里服务器地址填 `http://<Mac IP>:8000`，测试连接，选人物照片
   （可按住 Ctrl 同时选正脸 + 侧脸），点 Start。OBS 拉流地址：`rtsp://<Mac IP>:8554/out`、
   `rtmp://<Mac IP>:1935/out`、`srt://<Mac IP>:8890?streamid=read:out`。

服务管理（在 Mac 的 `~/deepcam/avatar` 目录）：
```bash
./service.sh status     # launchd 状态 + /api/status
./service.sh restart    # 改了默认数字人或配置后重启
./service.sh logs       # 看 logs/avatar-api.log 和 logs/mediamtx.log
./service.sh stop       # 停止并卸载服务（再次启用：./service.sh install）
```
- launchd 服务：`com.deepcam.avatar-api`、`com.deepcam.mediamtx`（plist 在 `~/Library/LaunchAgents/`）
- 端口：API :8000，RTSP :8554，RTMP :1935，SRT :8890
- API 没有鉴权，只在局域网 / Tailscale 内使用，不要把这些端口暴露到公网

## 注意
- 直播时尽量不要同时让 Qwen 推理（抢 GPU 会掉帧）
- TikTok 需要给 AI 生成内容打标签；TikTok LIVE Studio 没有 Mac 版，用 OBS + 推流码
