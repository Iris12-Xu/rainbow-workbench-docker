---
title: RainbowMC-NN Research Workbench
emoji: 🌈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# RainbowMC-NN Research Workbench (Docker / Hugging Face Spaces)

免密运行的 RainbowMC-NN 浏览器桌面工作台（Python 3.13 + Tkinter + Xvfb + openbox + x11vnc + noVNC/websockify）。

## 部署到 Hugging Face Spaces（免费 2 vCPU / 16GB 内存）

1. 登录 [Hugging Face](https://huggingface.co/new-space) 新建 Space：
   - **Space SDK**：选择 **Docker** → 模板选 **Blank**
   - **Hardware**：选择免费的 **CPU basic (2 vCPU · 16 GB)**
   - **Visibility**：按需选择 Public 或 Private
2. 把本目录（`hf-space/` 里的所有文件）推送到新建的 Space 仓库：

```powershell
cd e:\x1321\RainbowMC-NN\hf-space
git init
git checkout -b main
git add .
git commit -m "Deploy RainbowMC-NN workbench"
git remote add origin https://huggingface.co/spaces/<你的用户名>/<你的Space名>
git push -u origin main
```

3. 等待构建完成（首次约 2–4 分钟），即可直接在浏览器打开，无需任何密码。

## 迁移完成后停止本机 WSL 旧服务（可选）

如果不再需要本机 WSL 跑隧道和工作台，在 PowerShell 执行：

```powershell
wsl -d Ubuntu -- sudo systemctl disable --now rainbow-workbench-tunnel.service rainbow-workbench-proxy.service rainbow-workbench.service
```
