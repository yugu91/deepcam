# DeepCam - 远程 GPU 实时换脸服务 + Windows 虚拟摄像头客户端

## 目录结构

```
~/项目/deepcam/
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
└── deploy.sh               # 一键同步部署到 GPU 服务器（地址写在 deploy.env）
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

# DeepCam Avatar — 数字人实时直播（分支 `feature/digital-human`）

用摄像头里你本人的头部姿态、表情和嘴型，实时驱动一张数字人照片（LivePortrait），在 Mac Studio（Apple Silicon）本地运行，
输出到 OBS 虚拟摄像头或 RTMP，用于 TikTok 直播。声音用你自己的麦克风（在 OBS 里加音频源）。
原来的换脸版本原样保存在分支 `backup/deepcam-faceswap`。

```
avatar/
├── setup.sh            # 一次性安装：venv、LivePortrait（固定 commit）、模型权重
├── start_avatar.sh     # prepare / live / test 三个入口
├── prepare_avatar.py   # 照片裁成 9:16 胸像、放大到 1080x1920、测每张图的朝向 → manifest.json
├── engine.py           # 实时驱动引擎：人脸跟踪、相对姿态、平滑、限幅、多角度切换+交叉淡化
├── compositor.py       # 换背景：身体抠图离线算一次，头部区域每帧 RVM 抠图
├── sinks.py            # 预览窗口 / OBS 虚拟摄像头 / ffmpeg(VideoToolbox) 推流或存 mp4
├── live_avatar.py      # 命令行主程序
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

## 注意
- 直播时尽量不要同时让 Qwen 推理（抢 GPU 会掉帧）
- TikTok 需要给 AI 生成内容打标签；TikTok LIVE Studio 没有 Mac 版，用 OBS + 推流码
