# 📱 Phone Vision HA — 旧手机变身智能家居在场感应桌面时钟

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](https://www.python.org/)
[![Home Assistant MQTT](https://img.shields.io/badge/Home%20Assistant-MQTT%20Discovery-41BDF5.svg)](https://www.home-assistant.io/)

把吃灰的旧手机**免刷机、免装任何 App**，用浏览器一键改造成 **常亮智能桌面时钟 + 前置摄像头人体在场传感器**，通过 MQTT 自动发现零配置接入 **Home Assistant**（兼容米家官方 `Xiaomi Home` 等全部生态），实现 **人来秒开灯、人走自动关灯、智能家电联动**。

支持 **两种模式一键切换**：
1. **纯净无桌宠版（默认开箱即用）**：居中超大桌面时钟 + 房间在场状态 + 3 档亮屏柔光补光 + 旧手机电量上报。
2. **可选 DSH Live2D 桌宠版（一行配置开启）**：在 `.env` 填入本地 DSH 桌宠插件地址后，自动切换横屏左右分栏（时钟 + Live2D 桌宠），在 AI Agent **任务完成** 或 **卡住等待授权** 时自动发声与闪屏提醒。

---

## ✨ 核心亮点

- **零折腾接入旧手机**：不用刷原生 Linux、不用装第三方推流 App，Chrome / Edge 打开 HTTPS 页面即可调用前置摄像头与屏幕常亮（Wake Lock）。
- **前置摄像头 + 亮屏柔光补光（免红外）**：内置 **✨ 智能补光 / 💡 常亮补光 / 🌙 暗夜模式** 三档屏幕补光，借手机亮屏柔光照亮前方 1~2.5 米，暗光房间也能稳定识别人体。
- **超轻本地 AI，零显存占用**：不装庞大的 PyTorch，只用 `onnxruntime` 在 CPU 上跑 **12.9 MB** 的 `yolov8n-pose.onnx`；手机端先做 64×48 灰图帧差，有人走动第 1 帧 0 延迟触发、静止时每 5 秒发 1 帧心跳，后端空闲占用 **< 1% CPU / ~150 MB 内存**。
- **35 秒防抖 + 连续 3 帧空画面确认**：杜绝坐在电脑前静止不动时误关灯、灯光乱闪。
- **隐私优先，画面绝不落盘**：手机端仅在内存 Canvas 压缩发送，服务端推理完立即释放，不存任何照片或视频；支持 32 位鉴权 Token。
- **Home Assistant MQTT 自动发现（免写 YAML）**：连接 Broker 后自动生成 6 个干净实体：
  - `binary_sensor` **房间有人**（`Occupancy detected` / `Occupancy cleared`）
  - `sensor` **画面人数**
  - `sensor` **画面亮度**
  - `sensor` **旧手机电量**（配合智能插座可实现电量 >80% 断电、<30% 充电防鼓包）
  - `binary_sensor` **旧手机充电中**
  - `select` **感知模式**（`auto` / `always_on` / `paused`）
- **美学横竖屏布局**：单行毛玻璃悬浮底栏、支持「隐藏底栏沉浸模式」、每 60 秒 ±4px 防 OLED 烧屏微漂移。

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    Phone["旧手机浏览器 (HTTPS :8443/kiosk)<br/>大时钟 + 亮屏补光 + 前置帧差 + 电量"]
    Server["phone-vision-ha 容器<br/>ONNX yolov8n-pose (CPU) + 35s 防抖 + 自签 HTTPS"]
    MQTT["Mosquitto MQTT Broker (:1883)"]
    HA["Home Assistant (:8123)<br/>MQTT 自动发现 + 米家 / 智能家电自动化"]
    DSH["可选：本地 DSH Live2D 桌宠插件<br/>(只读 SSE 事件流 + 原声提示)"]

    Phone -- "HTTPS POST /api/frame (RAM only)" --> Server
    Server -- "MQTT Discovery + State" --> MQTT
    MQTT --> HA
    DSH -. "可选：配置 DSH_PET_URL 开启" .-> Server
    Server -. "同源只读代理 SSE/语音" .-> Phone
```

---

## 🚀 5 分钟快速部署

### 第 1 步：克隆仓库并准备 `.env`

```bash
git clone https://github.com/986346933/phone-vision-ha.git
cd phone-vision-ha
cp .env.example .env
```

编辑 `.env`，至少修改以下两项：
- `VISION_TOKEN`：改成你自己的 32 位随机字符；
- `LAN_HOST`：改成运行 Docker 这台电脑 / NAS 的局域网 IP（例如 `192.168.1.100`）；
- `DSH_PET_URL`：**留空即为纯净无桌宠版**；如需联动本地 DSH 桌宠再填写 `http://host.docker.internal:3081`。

### 第 2 步：下载 12.9 MB 轻量 ONNX 模型

- **Windows (PowerShell)**：
  ```powershell
  .\scripts\download-model.ps1
  ```
- **Linux / macOS / NAS**：
  ```bash
  bash scripts/download-model.sh
  ```

*(模型来源：[Xenova/yolov8-pose-onnx](https://huggingface.co/Xenova/yolov8-pose-onnx)，保存在 `models/yolov8n-pose.onnx`。)*

### 第 3 步：启动容器

- **情况 A：还没有装 Home Assistant（一键全家桶：HA + Mosquitto + Phone Vision）**
  ```bash
  docker compose up -d --build
  ```
  *(国内网络构建可加清华源加速：`docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple && docker compose up -d`)*

- **情况 B：家里已经有 Home Assistant 和 MQTT Broker（只启视觉服务）**
  先在 `.env` 里填好已有的 `MQTT_HOST` / `MQTT_PORT` / `MQTT_USER` / `MQTT_PASS`，再运行：
  ```bash
  docker compose -f docker-compose.standalone.yml up -d --build
  ```

### 第 4 步：接入 Home Assistant

1. 浏览器打开 `http://<你的IP>:8123` 初始化 Home Assistant；
2. 进入 **设置 → 设备与服务 → 添加集成 → 搜索 `MQTT`**：
   - 使用全家桶默认配置时：代理填 **`mosquitto`**，端口 **`1883`**，用户名密码留空，提交即可自动出现设备 **「旧手机在场感应 (Phone Vision)」** 和 6 个实体；
3. 如使用米家设备，可安装小米官方集成 [XiaoMi/ha_xiaomi_home](https://github.com/XiaoMi/ha_xiaomi_home) 扫码同步全部米家灯和开关。

### 第 5 步：打开旧手机页面

1. 电脑浏览器打开 `http://<你的IP>:8442/` 查看状态看板，点 **「📋 复制默认链接」**；
2. 在旧手机 **Chrome / Edge** 打开该 **`https://<你的IP>:8443/kiosk?token=...`** 链接：
   - 首次会弹出自签名证书警告，点 **「高级 → 继续前往」**（浏览器仅允许在 HTTPS 下开启前置摄像头与屏幕常亮）；
   - 点 **「🚀 一键启动」** 授权前置摄像头；
   - 建议点击浏览器菜单 **「添加到主屏幕」**，并点底部 **「⛶ 全屏」** + **「⚙️ 更多 → ✨ 隐藏底栏」** 获得最纯粹的桌面时钟体验！

---

## 💡 实用 Home Assistant 自动化配方

### 1. 人来开灯 + 人走关灯
- **人来开灯**：触发 `Occupancy detected` → *(可选条件：日落后到日出前 或 画面亮度 < 60)* → 打开灯光。
- **人走关灯**：触发 `Occupancy cleared`（**持续时间设 `2~5 分钟`**）→ 关闭灯光。

### 2. 白天人来开/人走关、晚上整夜常开（蚊香液 / 空气净化器）
适合晚上关灯睡觉摄像头看不见人、但希望整夜保持开启的设备：
- **自动化 A（开）**：触发器加两条（满足任意一条即可）—— `Occupancy detected` **或** 时间等于 `22:00` → 动作：打开开关。
- **自动化 B（关）**：
  - 触发器加两条：`Occupancy cleared`（持续 5 分钟） **或** 时间等于 `08:01`；
  - 条件加两条（**必须同时满足**）：① 时间晚于 `08:00` 且早于 `22:00`；② `Occupancy is not detected`；
  - 动作：关闭开关。

---

## 🐳 可选：开启 DSH Live2D 桌宠与任务完成 / 授权提醒

如果你在电脑上安装了 `dsh-pet-live2d` 插件，希望在离开电脑时由旧手机发声提醒「任务完成了」或「任务卡住等你点授权」：

1. 在 `.env` 中设置：
   ```env
   DSH_PET_URL=http://host.docker.internal:3081
   ```
2. 重启容器：`docker compose up -d vision-pose`；
3. 手机刷新 `/kiosk` 页面后会自动切换为 **横屏双栏（大时钟 + Live2D 桌宠）**，支持点击「🔔 试听」测试音量；如果想临时访问无桌宠纯净版，只需在链接末尾加上 `&pet=0`。

> **版权与隐私声明**：本仓库不包含任何第三方 Live2D 模型、贴图、语音或 Cubism Core 二进制文件，仅在用户主动配置 `DSH_PET_URL` 时对本机已安装插件提供只读同源代理（屏蔽写操作路由）。

---

## ❓ 常见问题 (FAQ)

- **手机打开 `IP:8443` 提示 `ERR_EMPTY_RESPONSE`（未发送任何数据）？**
  - 地址栏必须明确加上 **`https://`** 开头（例如 `https://192.168.1.100:8443/kiosk`）；或者先访问 `http://<你的IP>:8442` 再点顶部「打开旧手机面板」自动跳转。
- **Windows 电脑上手机连不上 `8443` / `8123`？**
  - 管理员身份打开 PowerShell，仅对局域网放行端口：
    ```powershell
    New-NetFirewallRule -DisplayName "Phone Vision HA (LAN)" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8123,8442,8443 -RemoteAddress 192.168.0.0/16
    ```
- **小米官方 `Xiaomi Home` 登录回调提示「找不到 `homeassistant.local`」？**
  - 直接把报错页面地址栏开头的 `homeassistant.local` 手动改成 `127.0.0.1`（后面的 `:8123/api/webhook/...?code=...` 保持不变）按回车即可完成授权。
- **旧手机 24 小时插电怎么保护电池防鼓包？**
  - 本项目已自动把旧手机电量上报给 Home Assistant（`旧手机电量` 实体），配一个十几块的智能插座即可在 HA 里设置「电量 ≥ 80% 自动断电、≤ 30% 自动充电」。

---

## 🙏 致谢

- 架构灵感来源于小黑盒社区关于「旧手机 + 轻量 ONNX 接入 Home Assistant」的 DIY 分享，在此基础上针对普通用户做了免刷机浏览器方案、前置摄像头亮屏补光、纯在场防抖优化与可选桌宠语音提醒。
- 姿态/人体检测模型权重来自 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) 与 [Xenova/yolov8-pose-onnx](https://huggingface.co/Xenova/yolov8-pose-onnx)。

## 📄 开源协议

本项目基于 [MIT License](./LICENSE) 开源。
