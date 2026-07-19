#!/bin/bash

# Finder에서 더블클릭하거나 터미널에서 실행하는 Mac Studio 설치 진입점.
# 실제 설치 로직은 scripts/install_mac_studio.sh 한 곳에서 관리한다.

set -u

SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
INSTALLER="${SCRIPT_DIR}/scripts/install_mac_studio.sh"

if [[ ! -f "${INSTALLER}" ]]; then
  printf 'ERROR: 설치 스크립트를 찾을 수 없습니다: %s\n' "${INSTALLER}" >&2
  status=1
else
  /bin/bash "${INSTALLER}" "$@"
  status=$?
fi

# Finder에서 실행했을 때 결과를 읽을 시간을 준다. CI/SSH에서는 멈추지 않는다.
if [[ -t 0 && "${KRX_INSTALL_NO_PAUSE:-0}" != "1" ]]; then
  printf '\n종료하려면 Return 키를 누르세요.'
  IFS= read -r _
fi

exit "${status}"
