#!/usr/bin/env bash
# Install the manual host under /userdata and attach it to the firmware control slot.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ $# != 1 || ! $1 =~ ^root@[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]]; then
    echo 'Usage: bash install-host-ssh.sh root@<IPv4-or-hostname>' >&2
    exit 2
fi
robot=$1
payload="$here/M1_Deploy_Host"
(cd "$payload" && sha256sum --quiet --strict -c SHA256SUMS)
manifest=$(sha256sum "$payload/SHA256SUMS" | cut -d ' ' -f1)

staging=$(ssh "$robot" "bash -s -- '$manifest'" <<'BOARD'
set -euo pipefail
app=/app/joyin
offset=/private/hw/control/offset.json
[[ -x $app/bin/plugman && -f $app/config/control_pm.json && -r $offset ]] ||
    { echo '原厂主控或标定缺失，未安装。' >&2; exit 1; }
[[ -f $app/lib/libwbc_ctrl_plugin.so && ! -L $app/lib/libwbc_ctrl_plugin.so ]] ||
    { echo '原厂主控库缺失，未安装。' >&2; exit 1; }
state=/run/walk_ref14999_shadow25.json
if [[ -f $state ]]; then
    host=$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("abi_host", ""))' "$state")
    case "$host" in
        /app/joyin/lib/m1_edu_walk_host|/userdata/M1_Deploy_Host/lib/m1_edu_walk_host)
            "${host%/lib/m1_edu_walk_host}/bin/m1-edu-walk" stop >&2 ;;
        /userdata/M1_Deploy_Host)
            (
                set +u
                if [[ -r /etc/profile.d/environment.sh ]]; then source /etc/profile.d/environment.sh; fi
                /usr/bin/python3 "$host/walk_trial.py" stop-abi
            ) >&2 ;;
        *)
            echo '无法识别旧会话，请用原入口停止后重试。' >&2
            exit 1 ;;
    esac
fi
if [[ -e $state ]] ||
    grep -qF ' /userdata/M1_Deploy_Host/' /proc/[0-9]*/maps 2>/dev/null; then
    echo '行走会话仍在使用中，请先用当前入口失能并停止行走。' >&2
    exit 1
fi
verified() (
    cd "$1" &&
    printf '%s  SHA256SUMS\n' "$2" | sha256sum --status -c - &&
    sha256sum --quiet --strict -c SHA256SUMS &&
    test -x bin/m1-edu-walk && test -x bin/start-control.sh
)
dest=/userdata/M1_Deploy_Host
if [[ -d $dest && ! -L $dest ]] && verified "$dest" "$1" >/dev/null 2>&1; then
    printf '%s\n' installed
    exit 0
fi
for candidate in /userdata/.M1_Deploy_Host.*; do
    [[ $candidate =~ ^/userdata/\.M1_Deploy_Host\.[a-zA-Z0-9]{6}$ &&
       -d $candidate && ! -L $candidate && -O $candidate &&
       -f $candidate/SHA256SUMS ]] || continue
    if verified "$candidate" "$1" >/dev/null 2>&1; then
        printf 'reuse %s\n' "$candidate"
        exit 0
    fi
done
new_stage=$(mktemp -d /userdata/.M1_Deploy_Host.XXXXXX)
printf 'upload %s\n' "$new_stage"
BOARD
)
if [[ $staging == installed ]]; then
    echo '宿主已是当前版本，无需重传。'
else
[[ $staging =~ ^(upload|reuse)\ (/userdata/\.M1_Deploy_Host\.[a-zA-Z0-9]{6})$ ]] ||
    { echo '未收到有效的板端宿主暂存路径。' >&2; exit 1; }
mode=${BASH_REMATCH[1]}
stage=${BASH_REMATCH[2]}
if [[ $mode == upload ]]; then
    scp -O -rp "$payload/bin" "$payload/lib" "$payload/SHA256SUMS" "$robot:$stage/" ||
        { echo "上传失败，未安装。机器人暂存目录：$stage" >&2; exit 1; }
else
    printf '复用已校验的暂存文件：%s\n' "$stage"
fi

ssh "$robot" "bash -s -- '$stage' '$manifest'" <<'BOARD'
set -euo pipefail
stage=$1
dest=/userdata/M1_Deploy_Host
main=/app/joyin/lib/libwbc_ctrl_plugin.so
offset=/private/hw/control/offset.json
exec 9>/run/m1-walk-host-install.lock
flock -n 9 || { echo '已有宿主安装任务，未切换。' >&2; exit 1; }
(
    cd "$stage" &&
    printf '%s  SHA256SUMS\n' "$2" | sha256sum --status -c - &&
    sha256sum --quiet --strict -c SHA256SUMS &&
    test -x bin/m1-edu-walk && test -x bin/start-control.sh
) || { echo '宿主校验失败，未安装。' >&2; exit 1; }
[[ -f $main && ! -L $main ]] || { echo '原厂主控库缺失，未安装。' >&2; exit 1; }
unchanged=$(sha256sum "$main" "$offset")
if [[ -e /run/walk_ref14999_shadow25.json ]] || grep -qF " $dest/" /proc/[0-9]*/maps 2>/dev/null; then
    echo '行走会话仍在使用中，请先用当前入口失能并停止行走。' >&2
    exit 1
fi
if [[ -L $dest || ( -e $dest && ! -d $dest ) ]]; then
    echo "不是普通目录，不替换：$dest" >&2
    exit 1
fi
backup=''
if [[ -d $dest ]]; then
    backup=$(mktemp -d /userdata/M1_Deploy_Host.before.XXXXXX)/previous
    mv -T -- "$dest" "$backup"
fi
if ! mv -nT -- "$stage" "$dest" || [[ -e $stage ]]; then
    if [[ -n $backup && ! -e $dest && ! -L $dest ]]; then
        mv -T -- "$backup" "$dest"
    fi
    echo "未切换宿主，暂存目录：$stage，旧宿主备份：${backup:-无}" >&2
    exit 1
fi
if ! printf '%s\n' "$unchanged" | sha256sum --quiet -c -; then
    mv -T -- "$dest" "$stage"
    if [[ -n $backup ]]; then mv -T -- "$backup" "$dest"; fi
    echo '安装期间原厂文件发生变化，已撤回宿主切换。' >&2
    exit 1
fi
if [[ -n $backup ]]; then printf '旧宿主备份：%s\n' "$backup"; fi
printf '宿主已安装：%s\n' "$dest"
BOARD
fi

ssh "$robot" 'bash -s' <<'BOARD'
set -euo pipefail
starter=/userdata/M1_Deploy_Host/bin/start-control.sh
run=/app/joyin/run.sh
[[ -x $starter && -f $run ]] || { echo '宿主或原厂启动脚本缺失，未接入开机。' >&2; exit 1; }
mkdir -p /userdata/log
/usr/bin/python3 - <<'PY'
from pathlib import Path
import re
import shutil
run = Path("/app/joyin/run.sh")
marker = "/userdata/M1_Deploy_Host/bin/start-control.sh"
lines = run.read_text().splitlines(keepends=True)
managed = f"{marker} &"
legacy = f"{marker} > /userdata/log/m1_edu_walk_boot.log 2>&1 &"
current = [i for i, line in enumerate(lines) if line.strip() == managed]
if current:
    if len(current) != 1 or any(line.strip() == legacy for line in lines):
        raise SystemExit("run.sh 中有重复的行走启动入口，未修改。")
    print("开机入口已接入。")
    raise SystemExit(0)
hits = [i for i, line in enumerate(lines)
        if line.strip() == legacy or
        ("plugman" in line and "control_pm.json" in line and not line.lstrip().startswith("#"))]
if len(hits) != 1:
    raise SystemExit(f"run.sh 中原厂 control 启动行有 {len(hits)} 处，未修改。")
backup = Path("/app/joyin/run.sh.before-m1-walk")
if not backup.exists():
    shutil.copy2(run, backup)
indent = re.match(r"[ \t]*", lines[hits[0]]).group(0)
lines[hits[0]] = f"{indent}{managed}\n"
run.write_text("".join(lines))
print(f"开机入口已接入，原脚本备份 {backup}")
PY
bash -n "$run"
BOARD
