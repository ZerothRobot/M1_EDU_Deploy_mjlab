# M1_EDU

[简体中文](README.md) | English

M1_EDU walking policy library with CPU inference and 18 joint targets.

`src/` policy, `include/` C API, `scripts/` deployment tools.

## Robot deployment

Use the included ARM64 policy library and host package to deploy the example policy. After Step 1, you can skip Step 2. If you modify the policy library source, rebuild it on your computer in Step 2.

### 1. Set up the environment

Run these commands on your Ubuntu 22.04 computer.

```bash
sudo apt update
sudo apt install git build-essential cmake libssl-dev nlohmann-json3-dev python3-venv ca-certificates openssh-client
```

For a first install, clone the GitHub repository's `main` branch.

```bash
git clone https://github.com/ZerothRobot/M1_EDU_Deploy_mjlab.git
cd M1_EDU_Deploy_mjlab
```

If you downloaded `Zeroth-M1-EDU-deployment.tar.gz`, extract it and enter `Zeroth-M1-EDU-deployment/`. If you already cloned from GitHub, run `git pull --ff-only origin main` from your local `main` branch to update.

### 2. Build the ARM64 policy library

Check your computer's architecture.

```bash
uname -m
```

Download the ARM64 SDK, then choose x86-64 for `x86_64` or ARM64 for `aarch64`.

```bash
python3 scripts/fetch_ort.py arm64
```

#### x86-64 computer

Add the ARM64 repositories. For custom x86-64 repository entries, set `arch=amd64` and keep the existing options.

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

#### ARM64 computer

```bash
cmake -S . -B build-arm64 -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT:PATH=.local/ort-sdk/arm64
```

#### Build

The build outputs `build-arm64/libm1_policy.so`.

```bash
cmake --build build-arm64 --target m1_policy -j2
```

This repository includes an initial ARM64 policy library that matches the current source, `prebuilt/arm64/libm1_policy.so`. Skip this build when the source is unchanged and pass `--build-dir prebuilt/arm64` when packaging. After changing the source, rebuild as described here and package with `build-arm64`.

### 3. Prepare and package the policy

Choose one of the following workflows.

#### A. Use the example policy

`m1-edu-example-policy.tar.gz` is already at the repository root. No PyTorch or training files are needed.

```bash
mkdir -p dist/walk-v1/export
tar -xzf m1-edu-example-policy.tar.gz -C dist/walk-v1/export
(cd dist/walk-v1/export && sha256sum -c SHA256SUMS)
```

#### B. Export your own model

To export your own training result, place these two files from the same run at the paths below. They are not included in the repository. The example policy above is enough to finish deployment.

- `training/checkpoint.pt`
- `training/params/env.yaml`

To export a different run, replace both files and keep these names. The YAML must come from that same run.

The exporter requires a new output directory. If `dist/walk-v1/export` already exists, choose a new directory and use its `policy.json` path in the packaging command.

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

A successful export writes `policy.json` and `policy.onnx` under `dist/walk-v1/export/` for the packaging step.

#### Package

Run this after the sample passes verification or your model exports successfully. When repackaging, choose a new output directory and update the upload path in Step 4.

Use the initial policy library included in the repository:

```bash
python3 scripts/deploy.py package --build-dir prebuilt/arm64 \
  --policy-config dist/walk-v1/export/policy.json --output dist/walk-v1/arm64
```

If you rebuilt the library in Step 2, change `--build-dir` to `build-arm64`.

### 4. Deploy to the robot

Run these commands from the repository on your computer. Use an M1 EDU robot with compatible firmware and valid calibration. Support the robot and disable its motors before replacing `ROBOT-IP` with the robot's address. Root SSH access is required.

#### Install the prebuilt host

The script installs the bundled host to `/userdata/M1_Deploy_Host/` and adds it to the robot's startup sequence.

```bash
HOST_PKG=$(mktemp -d)
tar -xzf userdata-host-pack.tar.gz -C "$HOST_PKG" &&
  bash "$HOST_PKG/userdata-host-pack/install-host-ssh.sh" root@ROBOT-IP
```

#### Upload the policy

Upload the policy from Step 3 to `/userdata/M1_EDU_WALK_POLICY/`. When using this directory for the first time, install the matching host before uploading the policy.

```bash
python3 scripts/deploy.py upload dist/walk-v1/arm64 --robot root@ROBOT-IP
```

A successful upload leaves `/userdata/M1_EDU_WALK_POLICY/SHA256SUMS` on the robot.

#### Reboot

Reboot the robot.

```bash
ssh root@ROBOT-IP 'reboot'
```

After reboot, keep the motors disabled and check that the updated host and expected policy are loaded.

```bash
ssh root@ROBOT-IP '/userdata/M1_Deploy_Host/bin/m1-edu-walk status'
ssh root@ROBOT-IP 'tail -n 80 /userdata/log/m1_edu_walk_boot.log'
```

The status should show the deployed model and its checkpoint SHA256. The example model is `model_14999.pt` with hash prefix `8224a6d4b6749c44`. The boot log should show `'primary_torque': True` and `试验已就绪` (ready). Complete these checks before use.

#### If startup fails

- If `/userdata/M1_EDU_WALK_POLICY/SHA256SUMS` is missing, finish the upload in this step.

## Servo PID

Open the menu from your computer after the host starts. Disable the robot before editing or restoring gains.

```bash
ssh -t root@ROBOT-IP '/userdata/M1_Deploy_Host/bin/m1-edu-walk pid'
```

- `1` reads all 18 walking joints. Use `pid read` to skip the menu.
- `2` edits one joint. `4` edits all 18. Leave fields blank to keep their values, then review and type `APPLY`.
- `3` restores the last change. Confirm with `y`.

`Write verified` or `Restore verified` confirms readback. Gains are not saved to flash.

## Acknowledgments

- Policy library dependencies include [ONNX Runtime](https://onnxruntime.ai/), [nlohmann/json](https://json.nlohmann.me/), and [OpenSSL](https://openssl-library.org/).
- Export dependencies include [PyTorch](https://pytorch.org/), [ONNX](https://onnx.ai/), [NumPy](https://numpy.org/), and [PyYAML](https://pyyaml.org/).

## License

**GNU General Public License v2.0 (GPL-2.0)**

This project is licensed under version 2 of the GNU General Public License as published by the Free Software Foundation, or any later version at your option (`GPL-2.0-or-later`). See [LICENSE](LICENSE) for the full terms. The policy library links OpenSSL 3 (Apache-2.0). Builds distributed together with OpenSSL 3 are conveyed under GPL-3.0-or-later.

**Sample copyright notice**

> Copyright (C) 2026 Suzhou JoyIn Technology Co., Ltd.
>
> This program is free software. You may redistribute and modify it under the GNU General Public License as published by the Free Software Foundation, version 2 or any later version at your option.

Keep the license text and copyright notices when distributing this project. When distributing binaries, provide the corresponding source as required by the applicable GPL terms. See [THIRD_PARTY.md](THIRD_PARTY.md) for third-party notices.
