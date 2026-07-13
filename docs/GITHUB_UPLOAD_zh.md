# 上传到 GitHub（Windows）

## 上传前必须检查

1. 删除或继续保留在 `.gitignore` 中：模型权重、checkpoint、基础模型和临时输出。
2. 不上传未经授权的傣族剪纸原图。
3. 不上传人工评价原始日志中的 IP 哈希、User-Agent、联系方式和可识别备注。
4. 修改 `CITATION.cff` 中的作者和仓库地址。
5. 确认 `pytest -q` 全部通过。

## 方式一：Git 命令（推荐）

### 第一步：安装 Git

安装 Git for Windows 后，在解压目录空白处右键打开 **Git Bash**。

### 第二步：在 GitHub 创建空仓库

建议仓库名：

```text
DaiCut-LoRA-plus
```

创建时不要勾选：

```text
Add a README file
Add .gitignore
Choose a license
```

因为本代码包已经包含 README 和 `.gitignore`。

### 第三步：执行命令

将下面 URL 替换成你新建仓库的地址：

```bash
git init -b main
git add .
git commit -m "Initial release of DaiCut-LoRA++ research code"
git remote add origin https://github.com/你的用户名/DaiCut-LoRA-plus.git
git remote -v
git push -u origin main
```

首次推送时，GitHub 可能要求浏览器登录或 Personal Access Token 验证。

## 方式二：使用本包 PowerShell 脚本

在项目根目录打开 PowerShell：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\publish_to_github.ps1 -RepoUrl "https://github.com/你的用户名/DaiCut-LoRA-plus.git"
```

## 后续更新代码

```bash
git add .
git commit -m "Update ADCS experiments and documentation"
git push
```

## 建议 GitHub 页面设置

仓库描述：

```text
Official research code for DaiCut-LoRA++: adaptive structure-quality-guided few-shot Dai paper-cut image generation.
```

Topics：

```text
stable-diffusion
lora
image-generation
intangible-cultural-heritage
paper-cut
image-quality-assessment
few-shot-learning
```

## 建议建立 Release

论文投稿时可建立 `v0.1.0` Release：

```text
DaiCut-LoRA++ paper submission code
```

Release 中只上传代码压缩包和小型复现实验数据，不要上传受版权限制的原始数据和模型权重。
