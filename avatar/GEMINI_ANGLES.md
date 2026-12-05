# 用 Gemini 生成多角度数字人照片（支持到 ~70° 转头）

LivePortrait 用一张照片只能自然转 ±20–25°。准备同一个人不同朝向的照片，引擎会按你实际转头的角度
自动切到最近的那张图，并交叉淡化过渡。每张图只需覆盖 ±20° 左右。

## 需要的 5 张图

| 文件名（放到 `avatar/assets/source/`） | 头部朝向 |
|---|---|
| `front.jpeg`（已有） | 正脸 0° |
| `left40.png` / `right40.png` | 头向画面左 / 右转约 40°（3/4 侧脸） |
| `left70.png` / `right70.png` | 头向画面左 / 右转约 70°（接近侧脸，仍能看到另一只眼睛的轮廓） |

## 提示词模板（每次都把 front.jpeg 作为参考图上传）

```
Use the attached photo as the exact reference. Same man, same face, same grey hair, same black
glasses, same dark grey blazer and grey shirt, same plain light-grey studio background, same lighting,
same camera position, framing and image size (portrait, full body). Keep the body and shoulders in
exactly the same position as the reference. Only change the head: turn his head about {40|70} degrees
to the {left|right} of the image, eyes looking in the same direction as the face, neutral closed-mouth
expression. Photorealistic, no other changes.
```

70° 的图可以加一句 `shoulders rotated slightly (about 10 degrees) in the same direction`，
否则只有头转、身体完全不动，看起来像脖子扭过去了。

## 检查要点
- 5 张图尺寸、人物在画面中的位置和大小要一致（不一致时 `prepare` 会按 front 的裁剪框统一裁，身体可能错位）
- 眼镜、发型、衣服细节一致，否则切换时会看到“换了个人”
- 嘴巴闭合、表情中性
- 运行 `./start_avatar.sh prepare assets/source/left40.png ...` 后会打印每张图实测的 yaw，
  理想情况大约是 0 / ±40 / ±70；相邻两张相差超过 45° 会警告

## 生成后

**方式一：客户端上传（推荐）**：客户端连上数字人服务器后点“选择人物图片...”，在文件框里按住 Ctrl
一次选中正脸和所有侧脸（顺序随意，服务器会自动找出最正的那张作为正脸并统一裁剪）。上传后状态栏会显示每张图实测的
yaw 和可转头范围，有问题（没检测到人脸、相邻角度差太大、两张角度重复）会弹窗提示。上传的数字人在服务重启后
不会保留，重启后要重新选一次；想长期作为默认数字人，用方式二。

**方式二：在 Mac Studio 上生成默认数字人**（服务启动时自动加载，需要 `./service.sh restart`）：
```bash
./start_avatar.sh prepare assets/source/left40.png assets/source/right40.png assets/source/left70.png assets/source/right70.png
```
