# M1 EDU host source

This directory contains the source for the host library in the deployment archive. [walk-build.json](walk-build.json) identifies the CMake build and source fingerprint. [lib_walk_policy.sha256](lib_walk_policy.sha256) identifies the shipped host library. [supported-mainline.sha256](supported-mainline.sha256) records the stock controller used as the firmware reference.

The host uses the JOYIN X5 SDK with stock ROS message packages and the plugman interface. Obtain the X5 SDK, toolchain image and compatible firmware separately. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md) for license scope. Reference deployment uses the prebuilt host and does not require the SDK.

Set `ROS_WS_DEMO` to the X5 SDK directory and `ONNXRUNTIME_ARM64_ROOT` to an ARM64 ONNX Runtime SDK directory. From this directory run:

```bash
bash scripts/build.sh x5 /absolute/path/to/new-host-build
python3 offline/test_handoff.py src/walk_plugin.cpp
```

If replacing the distributed host with a new build, refresh its binary hash, both archive manifests and the expected hash in `walk_trial.py`, and repeat firmware acceptance. This tree does not include the SDK, firmware or calibration.
