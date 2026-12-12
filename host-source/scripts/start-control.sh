#!/usr/bin/env bash
# Firmware control slot. The uploaded policy starts when its package is present.
set -eo pipefail
walk=/userdata/M1_Deploy_Host/bin/m1-edu-walk
bundle=/userdata/M1_EDU_WALK_POLICY
log=/userdata/log/m1_edu_walk_boot.log
if [[ -x $walk && -f $bundle/SHA256SUMS && -f $bundle/lib/libm1_policy.so && -f $bundle/model/policy.json ]]; then
    mkdir -p /userdata/log
    exec "$walk" boot > "$log" 2>&1
fi
if mkdir -p /userdata/log; then
    printf '宿主或策略包尚未就绪，启动原厂主控。策略目录：%s\n' "$bundle" > "$log" || true
fi
exec /app/joyin/bin/plugman /app/joyin/config/control_pm.json
