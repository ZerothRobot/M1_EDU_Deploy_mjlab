#!/usr/bin/env bash
# Reproducible local build; never connects to a robot.
set -euo pipefail
source_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: build.sh host|x5 BUILD_DIR [CMake options]'
    exit 0
fi
mode=${1:?usage: build.sh host|x5 BUILD_DIR}
case "$mode" in
  host|x5|inner) ;;
  *) echo "unknown walking build mode: $mode" >&2; exit 2 ;;
esac
out=$(realpath -m "${2:?usage: build.sh host|x5 OUTPUT}")
sdk=${ROS_WS_DEMO:-$HOME/work/ros_ws_demo}
shift 2
mkdir -p "$out"
case "$mode" in
host)
  export PATH=/usr/bin:/bin
  set +u  # The ROS environment hooks read unset variables.
  source /opt/ros/humble/setup.bash
  set -u
  cmake -S "$source_dir" -B "$out" -DCMAKE_BUILD_TYPE=Release \
    -DJOYIN_PATH="$sdk/joyin_ws/core/install" \
    -Dplan_DIR="${HOST_MSG_PREFIX:?native hardware/plan messages prefix}/share/plan/cmake" \
    -Dhardware_DIR="${HOST_MSG_PREFIX}/share/hardware/cmake" \
    -DONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-$source_dir/.local/onnxruntime/x64}" "$@"
  cmake --build "$out" -j2 ;;
x5)
  docker run --rm --network none -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
    -v "${ONNXRUNTIME_ARM64_ROOT:-$source_dir/.local/onnxruntime/arm64}:/onnxruntime:ro" \
    -v "$sdk:/home/work/ros_ws_demo:ro" -v "$source_dir:/source:ro" -v "$out:/output" \
    "${MINI_X5_BUILD_IMAGE:-pc_tros_ubuntu22.04:v1.0.0}" bash /source/scripts/build.sh inner /output "$@" ;;
inner)
  set +u  # The ROS environment hooks read unset variables.
  source /opt/ros/humble/setup.bash
  set -u
  sdk=/home/work/ros_ws_demo
  export ROS_VERSION=2 TARGET_ARCH=aarch64 TARGET_TRIPLE=aarch64-linux-gnu CROSS_COMPILE=/usr/bin/aarch64-linux-gnu-
  export JOYIN_PATH="$sdk/joyin_ws/core/install"
  export PKG_CONFIG_PATH="$sdk/sysroot_docker/usr/lib/aarch64-linux-gnu/pkgconfig"
  trap 'chown -R "$HOST_UID:$HOST_GID" "$out"' EXIT
  cmake -S "$source_dir" -B "$out" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$sdk/joyin_ws/robot_dev_config/aarch64_toolchainfile.cmake" \
    -DJOYIN_PATH="$JOYIN_PATH" -Dhardware_DIR="$JOYIN_PATH/share/hardware/cmake" -Dplan_DIR="$JOYIN_PATH/share/plan/cmake" \
    -DONNXRUNTIME_ROOT=/onnxruntime -DOPENSSL_ROOT_DIR="$sdk/sysroot_docker/usr_x5" "$@"
  cmake --build "$out" -j2 ;;
*) exit 2 ;;
esac
