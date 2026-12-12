#!/usr/bin/env bash
# Prepare the included 14999 policy and optionally install it on an M1 EDU.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/deploy-reference.sh {--prepare-only|root@ROBOT-IP}" >&2
  exit 2
fi
case "$1" in
  --prepare-only) robot= ;;
  *) [[ $1 =~ ^root@[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]] || { echo "Expected root@ROBOT-IP" >&2; exit 2; }
     robot=$1 ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
mkdir -p "$root/dist"
work=$(mktemp -d "$root/dist/ref14999.XXXXXX")
mkdir -p "$work/export" "$work/host"
tar -xzf "$root/m1-edu-example-policy.tar.gz" -C "$work/export"
(cd "$work/export" && sha256sum --strict -c SHA256SUMS)
python3 "$root/scripts/deploy.py" package --build-dir "$root/prebuilt/arm64" \
  --policy-config "$work/export/policy.json" --output "$work/arm64"
tar -xzf "$root/userdata-host-pack.tar.gz" -C "$work/host"
payload="$work/host/userdata-host-pack/M1_Deploy_Host"
(cd "$payload" && sha256sum --quiet --strict -c SHA256SUMS)
python3 "$payload/lib/m1_edu_walk_host/walk_trial.py" host-safety-mode | grep -Fx fall-disable-latch-v2
python3 "$payload/lib/m1_edu_walk_host/walk_trial.py" policy-dir | grep -Fx /userdata/M1_EDU_WALK_POLICY
printf 'Prepared policy: %s\n' "$work/arm64"

if [[ -n $robot ]]; then
  # Check the existing firmware before installing the boot hook.
  ssh "$robot" '
    set -eu
    app=/app/joyin
    main="$app/lib/libwbc_ctrl_plugin.so"
    test -x "$app/bin/plugman" && test -r "$app/config/control_pm.json" &&
    test -r /private/hw/control/offset.json && test -f "$main" &&
    grep -aqF ControlBaselineMotionEnable_topic "$main" &&
    grep -aqF ControlBaselineMotionActive_topic "$main" ||
    { echo "Incompatible firmware or missing calibration. Nothing was installed." >&2; exit 1; }
  '
  bash "$work/host/userdata-host-pack/install-host-ssh.sh" "$robot"
  python3 "$root/scripts/deploy.py" upload "$work/arm64" --robot "$robot"
  printf 'Upload complete. Reboot manually, then run m1-edu-walk status.\n'
fi
