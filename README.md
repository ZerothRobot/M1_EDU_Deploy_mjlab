# M1_EDU

简体中文 | [English](README_EN.md)

M1_EDU 行走部署库，在 CPU 上推理并输出 18 个关节目标。

`src/` 策略实现，`include/` C 接口，`scripts/` 部署工具。

## 真机部署

使用仓库附带的 ARM64 行走策略库和宿主包部署示例策略时，完成第 1 步后可跳过第 2 步。修改策略库源码后，按第 2 步在电脑上重新编译。

### 1. 准备环境

在本地 Ubuntu 22.04 终端执行。

```bash
sudo apt update
sudo apt install git build-essential cmake libssl-dev nlohmann-json3-dev python3-venv ca-certificates openssh-client
```

首次使用时，克隆 GitHub 仓库的 `main` 分支。

```bash
git clone https://github.com/ZerothRobot/M1_EDU_Deploy_mjlab.git
cd M1_EDU_Deploy_mjlab
```

如果下载了 `Zeroth-M1-EDU-deployment.tar.gz`，解压后进入 `Zeroth-M1-EDU-deployment/`。已从 GitHub 克隆过的用户，可以在本地 `main` 分支执行 `git pull --ff-only origin main` 更新。

### 2. 编译 ARM64 策略库

查看电脑架构。

```bash
uname -m
```

先下载 ARM64 SDK，再按 `x86_64` 或 `aarch64` 选择下方步骤。

```bash
python3 scripts/fetch_ort.py arm64
```

#### x86-64 电脑

添加 ARM64 源。自定义 x86-64 源限定为 `amd64`，保留其他选项。

```bash
sudo sed -i -E 's/^(deb(-src)?)[[:space:]]+(https?:)/\1 [arch=amd64] \3/' /etc/apt/sources.list
sudo dpkg --add-architecture arm64
printf '%s\n' \
  'deb [arch=arm64] https://ports.ubuntu.com/ubuntu-ports jammy main' \
  'deb [arch=arm64] https://ports.ubuntu.com/ubuntu-ports jammy-updates main' \
  'deb [arch=arm64] https://ports.ubuntu.com/ubuntu-ports jammy-security main' \
  | sudo tee /etc/apt/sources.list.d/m1-edu-arm64.list
```

```bash
sudo apt update
sudo apt install gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libssl-dev:arm64
```

```bash
cmake -S . -B build-arm64 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DONNXRUNTIME_ROOT:PATH=.local/ort-sdk/arm64 \
  -DOPENSSL_INCLUDE_DIR=/usr/include \
  -DOPENSSL_CRYPTO_LIBRARY=/usr/lib/aarch64-linux-gnu/libcrypto.so
```

#### ARM64 电脑

```bash
cmake -S . -B build-arm64 -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT:PATH=.local/ort-sdk/arm64
```

#### 编译

生成 `build-arm64/libm1_policy.so`。

```bash
cmake --build build-arm64 --target m1_policy -j2
```

仓库已附带与当前源码一致的初始 ARM64 策略库 `prebuilt/arm64/libm1_policy.so`。不修改源码时可以不编译，下一步打包使用 `--build-dir prebuilt/arm64`。修改源码后按本节重新编译，打包改用 `build-arm64`。

### 3. 准备并打包策略

下面两种方式选一种。

#### A. 使用示例策略

仓库根目录已有 `m1-edu-example-policy.tar.gz`。这条流程不需要 PyTorch 或训练文件。

```bash
mkdir -p dist/walk-v1/export
tar -xzf m1-edu-example-policy.tar.gz -C dist/walk-v1/export
(cd dist/walk-v1/export && sha256sum -c SHA256SUMS)
```

#### B. 导出自己的模型

使用自己的训练结果时，把同一次训练的两个文件放到下面的路径。仓库不附带这两个文件；按上一节的示例策略即可完成部署。

- `training/checkpoint.pt`
- `training/params/env.yaml`

换模型时，用另一次训练的检查点和该次运行的 `params/env.yaml` 覆盖这两个路径，文件名保持不变。

导出工具需要一个尚不存在的输出目录。如果 `dist/walk-v1/export` 已存在，请换一个目录，并在后面的打包命令中使用对应的 `policy.json` 路径。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
.venv/bin/python -m pip install -r requirements-export.txt
```

```bash
.venv/bin/python scripts/export_policy.py \
  --checkpoint training/checkpoint.pt \
  --training-config training/params/env.yaml \
  --output dist/walk-v1/export
```

导出成功后，`dist/walk-v1/export/` 中有 `policy.json` 和 `policy.onnx`，供下一步打包使用。

#### 打包

解压校验或模型导出通过后执行。重新打包请换输出目录，并更新第 4 步的上传路径。

使用仓库附带的初始策略库：

```bash
python3 scripts/deploy.py package --build-dir prebuilt/arm64 \
  --policy-config dist/walk-v1/export/policy.json --output dist/walk-v1/arm64
```

若已按第 2 步重新编译，把 `--build-dir` 改为 `build-arm64`。

### 4. 部署到机器人

以下命令在电脑的仓库目录执行。机器人需使用兼容的 M1 EDU 固件，并已完成标定。先支撑好机器人并使其失能，再将 `IP地址` 换成机器人 IP（需 root SSH）。

#### 安装预编译宿主

脚本将仓库自带的宿主包安装到 `/userdata/M1_Deploy_Host/`，并接入开机入口。

```bash
HOST_PKG=$(mktemp -d)
tar -xzf userdata-host-pack.tar.gz -C "$HOST_PKG" &&
  bash "$HOST_PKG/userdata-host-pack/install-host-ssh.sh" root@IP地址
```

#### 上传策略

将第 3 步在电脑上打好的策略上传到 `/userdata/M1_EDU_WALK_POLICY/`。第一次使用这一目录时，先安装配套宿主，再上传策略。

```bash
python3 scripts/deploy.py upload dist/walk-v1/arm64 --robot root@IP地址
```

上传成功后，机器人上存在 `/userdata/M1_EDU_WALK_POLICY/SHA256SUMS`。

#### 重启

重启机器。

```bash
ssh root@IP地址 'reboot'
```

重启后保持失能，确认新版宿主与预期策略均已加载。

```bash
ssh root@IP地址 '/userdata/M1_Deploy_Host/bin/m1-edu-walk status'
ssh root@IP地址 'tail -n 80 /userdata/log/m1_edu_walk_boot.log'
```

`status` 应显示部署模型及其权重 SHA256。示例模型为 `model_14999.pt`，权重哈希前缀为 `8224a6d4b6749c44`。启动日志应包含 `'primary_torque': True` 和 `试验已就绪`。检查通过后可开始使用。

#### 启动失败

- 若缺少 `/userdata/M1_EDU_WALK_POLICY/SHA256SUMS`，先完成本节的上传。

## 舵机 PID

宿主启动后，在电脑终端打开菜单。修改或恢复前先使机器人失能。

```bash
ssh -t root@IP地址 '/userdata/M1_Deploy_Host/bin/m1-edu-walk pid'
```

- `1` 查看 18 个行走关节。`pid read` 可跳过菜单。
- `2` 修改单个关节，`4` 批量修改。留空保留原值，核对后输入 `APPLY`。
- `3` 恢复上次修改，输入 `y` 确认。

`Write verified` 或 `Restore verified` 表示回读通过。参数不写入 Flash。

## 致谢

- 策略库 [ONNX Runtime](https://onnxruntime.ai/)、[nlohmann/json](https://json.nlohmann.me/) 和 [OpenSSL](https://openssl-library.org/)。
- 导出依赖 [PyTorch](https://pytorch.org/)、[ONNX](https://onnx.ai/)、[NumPy](https://numpy.org/) 和 [PyYAML](https://pyyaml.org/)。

## 许可证

**GNU 通用公共许可证 v2.0 (GPL-2.0)**

本项目按自由软件基金会发布的 GNU 通用公共许可证第 2 版，或由您选择的任何后续版本（`GPL-2.0-or-later`）发布。完整条款见仓库根目录的 [LICENSE](LICENSE)。策略库链接 OpenSSL 3（Apache-2.0）。与 OpenSSL 3 一起分发时，按 GPL-3.0-or-later 提供。

**版权声明示例**

> Copyright (C) 2026 Suzhou JoyIn Technology Co., Ltd. Copyright (C) 2026 苏州乐享智能科技有限公司
>
> 本程序为自由软件。您可以按照自由软件基金会发布的 GNU 通用公共许可证第 2 版，或由您选择的任何后续版本，重新分发和修改本程序。

对外分发时，请保留许可文本和版权声明。分发二进制时，应按所适用的 GPL 条款提供对应源代码。第三方依赖与既有版权声明见 [THIRD_PARTY.md](THIRD_PARTY.md)。
