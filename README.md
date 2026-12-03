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
└── deploy.sh               # 一键同步部署到 user@your-gpu-server
```

## 快速部署与使用

1. **部署/更新服务端**（在 Mac 执行）：
   ```bash
   cd ~/项目/deepcam && bash deploy.sh
   ```
2. **下载 Windows 客户端**：
   在 Windows 浏览器打开 `http://<服务器IP>:8000/api/client.zip` 下载解压，双击 `start_client.bat`。
3. **OBS 拉流地址**（点击 Start 后即可拉流）：
   - RTSP（最低延迟）：`rtsp://<服务器IP>:8554/out`
   - RTMP（通用兼容）：`rtmp://<服务器IP>:1935/out`
   - SRT（抗抖动）：`srt://<服务器IP>:8890?streamid=read:out`
