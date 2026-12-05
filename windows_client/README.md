# DeepCam Windows 客户端使用说明

## 1. 环境准备（仅首次需要）

1. **Python 3.10+**（安装时勾选 `Add Python to PATH`）
2. **FFmpeg**：**无需安装**。客户端已自带 `ffmpeg\ffmpeg.exe`（FFmpeg 8.1，GPL 版本，许可见 `ffmpeg\LICENSE.txt`），解压时请保留整个 `ffmpeg` 文件夹，不需要配置环境变量。
3. **虚拟摄像头驱动**（二选一）：
   - **推荐**：安装 [OBS Studio](https://obsproject.com/)（会自动安装 OBS Virtual Camera 驱动，使用时**无需打开 OBS 主程序**）。
   - 或安装 [UnityCapture](https://github.com/schellingb/UnityCapture)。

## 2. 一键启动

双击 **`start_client.bat`**（首次会自动创建 `.venv` 并安装依赖）：

1. 确认服务器地址（默认 `http://<服务器IP>:8000`），点击 **测试连接**。
2. 选择本地摄像头编号与分辨率（建议 `640x480` @ `30fps` 延迟最低）。
3. 点击 **选择人物图片...** 上传正面人像（运行中也随时可点击更换人物）。
   连数字人服务器时可以按住 Ctrl 一次多选同一人的正脸 + 左/右侧脸照片（最多 7 张），转头幅度更大；照片要求见 `avatar/GEMINI_ANGLES.md`。
4. 勾选 **同时输出为 Windows 本地虚拟摄像头**，点击 **▶ Start 开始换脸**。
5. 在浏览器 / Zoom / Telegram / 腾讯会议等应用中选择 **OBS Virtual Camera** 即可看到实时换脸画面。

## 3. 在 OBS 中直接拉流（可选）

点击界面中的 **复制** 按钮，在 OBS 中添加 **媒体源 (Media Source)**：
- 取消勾选「本地文件」
- 输入栏粘贴以下任一地址：
  - **RTSP（最低延迟）**：`rtsp://<服务器IP>:8554/out`
  - **RTMP（通用兼容）**：`rtmp://<服务器IP>:1935/out`
  - **SRT（跨网抗抖动）**：`srt://<服务器IP>:8890?streamid=read:out`

## 4. 仅拉流转虚拟摄像头（命令行）

如果只想把已有流地址转为 Windows 虚拟摄像头：
```powershell
.venv\Scripts\python.exe pull_vcam.py rtsp://<服务器IP>:8554/out
```
