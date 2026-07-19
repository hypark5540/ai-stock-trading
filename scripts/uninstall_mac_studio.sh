#!/bin/bash

# LaunchAgent만 제거한다. config/state/log는 기본적으로 보존한다.

set -Eeuo pipefail
umask 077

[[ -n "${HOME:-}" ]] || {
  printf '[KRX uninstaller] ERROR: 유효한 HOME 디렉터리가 필요합니다.\n' >&2
  exit 1
}

readonly SHADOW_LABEL="com.hypark5540.krx-shadow"
readonly DASHBOARD_LABEL="com.hypark5540.krx-dashboard"
readonly APP_SUPPORT="${HOME}/Library/Application Support/KRXAITrader"
readonly LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
readonly SHADOW_PLIST="${LAUNCH_AGENTS_DIR}/${SHADOW_LABEL}.plist"
readonly DASHBOARD_PLIST="${LAUNCH_AGENTS_DIR}/${DASHBOARD_LABEL}.plist"
CURRENT_UID="$(id -u)"
readonly CURRENT_UID
readonly GUI_DOMAIN="gui/${CURRENT_UID}"

info() {
  printf '[KRX uninstaller] %s\n' "$*"
}

die() {
  printf '[KRX uninstaller] ERROR: %s\n' "$*" >&2
  exit 1
}

remove_agent() {
  local label="$1"
  local plist="$2"

  /bin/launchctl bootout "${GUI_DOMAIN}/${label}" >/dev/null 2>&1 || true
  /bin/rm -f "${plist}"
  info "LaunchAgent를 제거했습니다: ${label}"
}

main() {
  [[ "$(uname -s)" == "Darwin" ]] || die "이 제거기는 macOS 전용입니다."
  [[ "$(id -u)" -ne 0 ]] || die "sudo/root로 실행하지 마세요. 설치한 사용자로 실행하세요."

  remove_agent "${DASHBOARD_LABEL}" "${DASHBOARD_PLIST}"
  remove_agent "${SHADOW_LABEL}" "${SHADOW_PLIST}"

  if [[ "${KRX_PURGE_DATA:-0}" == "1" ]]; then
    if [[ "${KRX_CONFIRM_PURGE:-}" != "DELETE_KRX_AI_TRADER_DATA" ]]; then
      die "데이터 삭제에는 KRX_CONFIRM_PURGE=DELETE_KRX_AI_TRADER_DATA가 함께 필요합니다."
    fi
    /bin/rm -rf "${APP_SUPPORT}"
    info "config/state/log를 영구 삭제했습니다: ${APP_SUPPORT}"
  else
    info "config/state/log는 보존했습니다: ${APP_SUPPORT}"
    info "영구 삭제하려면 KRX_PURGE_DATA=1 KRX_CONFIRM_PURGE=DELETE_KRX_AI_TRADER_DATA를 함께 지정하세요."
  fi
}

main "$@"
