#!/bin/bash

# KRX AI Trader의 사용자 계정용 Mac Studio 설치기.
# - sudo 없이 ~/Library/LaunchAgents에 설치
# - bootstrap_only만 실행하며 전략·브로커·실제/KIS 주문 코드를 사용하지 않음
# - 기존 config와 state는 덮어쓰거나 삭제하지 않음

set -Eeuo pipefail
umask 077

[[ -n "${HOME:-}" ]] || {
  printf '[KRX installer] ERROR: 유효한 HOME 디렉터리가 필요합니다.\n' >&2
  exit 1
}

readonly SHADOW_LABEL="com.hypark5540.krx-shadow"
readonly DASHBOARD_LABEL="com.hypark5540.krx-dashboard"
SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
readonly SCRIPT_DIR
REPO_ROOT="$(cd -P "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)"
readonly REPO_ROOT
readonly APP_SUPPORT="${HOME}/Library/Application Support/KRXAITrader"
readonly CONFIG_DIR="${APP_SUPPORT}/config"
readonly STATE_DIR="${APP_SUPPORT}/state"
readonly LOG_DIR="${APP_SUPPORT}/logs"
readonly SHADOW_CONFIG="${CONFIG_DIR}/shadow.yaml"
readonly SHADOW_ENV="${CONFIG_DIR}/shadow.env"
readonly LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
readonly SHADOW_PLIST="${LAUNCH_AGENTS_DIR}/${SHADOW_LABEL}.plist"
readonly DASHBOARD_PLIST="${LAUNCH_AGENTS_DIR}/${DASHBOARD_LABEL}.plist"
readonly SHADOW_TEMPLATE="${REPO_ROOT}/ops/${SHADOW_LABEL}.plist.template"
readonly DASHBOARD_TEMPLATE="${REPO_ROOT}/ops/${DASHBOARD_LABEL}.plist.template"
readonly CONFIG_TEMPLATE="${REPO_ROOT}/configs/shadow.yaml"
readonly ENV_TEMPLATE="${REPO_ROOT}/configs/shadow.env.example"
readonly PYTHON_VERSION="3.12"
VENV_DIR="${REPO_ROOT}/.venv"
PYTHON="${VENV_DIR}/bin/python"
CURRENT_UID="$(id -u)"
readonly CURRENT_UID
readonly GUI_DOMAIN="gui/${CURRENT_UID}"

info() {
  printf '[KRX installer] %s\n' "$*"
}

warn() {
  printf '[KRX installer] WARNING: %s\n' "$*" >&2
}

die() {
  printf '[KRX installer] ERROR: %s\n' "$*" >&2
  exit 1
}

require_file() {
  [[ -f "$1" ]] || die "필수 파일이 없습니다: $1"
}

preflight_host() {
  [[ "$(uname -s)" == "Darwin" ]] || die "이 설치기는 macOS 전용입니다."
  [[ "$(id -u)" -ne 0 ]] || die "sudo/root로 실행하지 마세요. 로그인한 사용자로 실행하세요."
  [[ -n "${HOME:-}" && -d "${HOME}" ]] || die "유효한 HOME 디렉터리가 필요합니다."
  [[ -x /bin/launchctl ]] || die "/bin/launchctl을 찾을 수 없습니다."
  [[ -x /usr/bin/plutil ]] || die "/usr/bin/plutil을 찾을 수 없습니다."

  require_file "${REPO_ROOT}/pyproject.toml"
  require_file "${REPO_ROOT}/uv.lock"
  require_file "${CONFIG_TEMPLATE}"
  require_file "${ENV_TEMPLATE}"
  require_file "${SHADOW_TEMPLATE}"
  require_file "${DASHBOARD_TEMPLATE}"

  case "${KRX_INSTALL_UV:-1}" in
    0 | 1) ;;
    *) die "KRX_INSTALL_UV는 0 또는 1이어야 합니다." ;;
  esac
  case "${KRX_INSTALL_DASHBOARD:-1}" in
    0 | 1) ;;
    *) die "KRX_INSTALL_DASHBOARD는 0 또는 1이어야 합니다." ;;
  esac

  if [[ "$(uname -m)" != "arm64" ]]; then
    warn "arm64가 아닌 Mac입니다. 설치는 계속하지만 Mac Studio 대상 검증 범위 밖입니다."
  fi
}

find_uv() {
  if [[ -n "${KRX_UV_BIN:-}" ]]; then
    [[ -x "${KRX_UV_BIN}" ]] || die "KRX_UV_BIN이 실행 파일이 아닙니다: ${KRX_UV_BIN}"
    UV_BIN="${KRX_UV_BIN}"
    return
  fi

  if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
    return
  fi

  local candidate
  for candidate in "${HOME}/.local/bin/uv" "${HOME}/.cargo/bin/uv"; do
    if [[ -x "${candidate}" ]]; then
      UV_BIN="${candidate}"
      return
    fi
  done

  if [[ "${KRX_INSTALL_UV:-1}" == "0" ]]; then
    die "uv가 없습니다. 직접 설치하거나 KRX_UV_BIN을 지정하세요. 자동 설치는 KRX_INSTALL_UV=0으로 비활성화돼 있습니다."
  fi

  [[ -x /usr/bin/curl ]] || die "uv 자동 설치에 /usr/bin/curl이 필요합니다."
  info "공식 Astral 설치 스크립트로 uv를 설치합니다. (건너뛰기: KRX_INSTALL_UV=0)"
  /usr/bin/curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh \
    | /usr/bin/env UV_NO_MODIFY_PATH=1 sh

  for candidate in "${HOME}/.local/bin/uv" "${HOME}/.cargo/bin/uv"; do
    if [[ -x "${candidate}" ]]; then
      UV_BIN="${candidate}"
      return
    fi
  done
  die "uv 설치 후 실행 파일을 찾지 못했습니다."
}

prepare_directories_and_config() {
  /bin/mkdir -p "${CONFIG_DIR}" "${STATE_DIR}" "${LOG_DIR}" "${LAUNCH_AGENTS_DIR}"
  /bin/chmod 700 "${APP_SUPPORT}" "${CONFIG_DIR}" "${STATE_DIR}" "${LOG_DIR}"

  if [[ ! -e "${SHADOW_CONFIG}" ]]; then
    /usr/bin/install -m 600 "${CONFIG_TEMPLATE}" "${SHADOW_CONFIG}"
    info "안전한 기본 shadow 설정을 만들었습니다: ${SHADOW_CONFIG}"
  else
    [[ -f "${SHADOW_CONFIG}" ]] || die "설정 경로가 일반 파일이 아닙니다: ${SHADOW_CONFIG}"
    /bin/chmod 600 "${SHADOW_CONFIG}"
    info "기존 shadow 설정을 보존합니다: ${SHADOW_CONFIG}"
  fi

  if [[ ! -e "${SHADOW_ENV}" ]]; then
    /usr/bin/install -m 600 "${ENV_TEMPLATE}" "${SHADOW_ENV}"
    info "비밀값 파일을 만들었습니다: ${SHADOW_ENV}"
  else
    [[ -f "${SHADOW_ENV}" ]] || die "환경 설정 경로가 일반 파일이 아닙니다: ${SHADOW_ENV}"
    /bin/chmod 600 "${SHADOW_ENV}"
    info "기존 비밀값 파일을 보존합니다: ${SHADOW_ENV}"
  fi
}

sync_environment() {
  info "재현 가능한 Python ${PYTHON_VERSION} 런타임을 준비합니다."
  "${UV_BIN}" python install "${PYTHON_VERSION}"
  info "잠금 파일 그대로 Python 환경을 동기화합니다."
  (
    cd "${REPO_ROOT}"
    /usr/bin/env UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv" \
      "${UV_BIN}" sync --python "${PYTHON_VERSION}" --frozen --no-dev
  )
  [[ -d "${VENV_DIR}" ]] || die "설치 후 가상환경을 찾을 수 없습니다: ${VENV_DIR}"
  VENV_DIR="$(cd -P "${VENV_DIR}" >/dev/null 2>&1 && pwd)"
  PYTHON="${VENV_DIR}/bin/python"
  [[ -x "${PYTHON}" ]] || die "설치 후 Python을 찾을 수 없습니다: ${PYTHON}"
}

render_plist() {
  local template="$1"
  local destination="$2"
  local kind="$3"
  local temporary

  temporary="$(/usr/bin/mktemp "${destination}.tmp.XXXXXX")"
  /bin/cp "${template}" "${temporary}"

  /usr/bin/plutil -replace ProgramArguments.0 -string "${PYTHON}" "${temporary}"
  /usr/bin/plutil -replace WorkingDirectory -string "${REPO_ROOT}" "${temporary}"
  /usr/bin/plutil -replace EnvironmentVariables.HOME -string "${HOME}" "${temporary}"

  if [[ "${kind}" == "shadow" ]]; then
    /usr/bin/plutil -replace ProgramArguments.6 -string "${SHADOW_CONFIG}" "${temporary}"
    /usr/bin/plutil -replace ProgramArguments.8 -string "${SHADOW_ENV}" "${temporary}"
    /usr/bin/plutil -replace ProgramArguments.10 -string "${STATE_DIR}" "${temporary}"
    /usr/bin/plutil -replace StandardOutPath -string "${LOG_DIR}/shadow.out.log" "${temporary}"
    /usr/bin/plutil -replace StandardErrorPath -string "${LOG_DIR}/shadow.err.log" "${temporary}"
  elif [[ "${kind}" == "dashboard" ]]; then
    /usr/bin/plutil -replace ProgramArguments.6 -string "${STATE_DIR}" "${temporary}"
    /usr/bin/plutil -replace StandardOutPath -string "${LOG_DIR}/dashboard.out.log" "${temporary}"
    /usr/bin/plutil -replace StandardErrorPath -string "${LOG_DIR}/dashboard.err.log" "${temporary}"
  else
    /bin/rm -f "${temporary}"
    die "알 수 없는 plist 종류입니다: ${kind}"
  fi

  /usr/bin/plutil -lint "${temporary}" >/dev/null
  /bin/chmod 600 "${temporary}"
  /bin/mv -f "${temporary}" "${destination}"
}

run_doctor() {
  info "서비스 시작 전 안전성 검사를 실행합니다."
  /usr/bin/env KRX_EXECUTION_MODE=bootstrap_only \
    "${PYTHON}" -m krx_ai_trader.cli shadow doctor \
    --config "${SHADOW_CONFIG}" \
    --env-file "${SHADOW_ENV}" \
    --state-dir "${STATE_DIR}"
}

replace_agent() {
  local label="$1"
  local plist="$2"

  # 이미 로드된 동일 서비스가 없어도 성공으로 취급한다.
  /bin/launchctl bootout "${GUI_DOMAIN}/${label}" >/dev/null 2>&1 || true
  /bin/launchctl enable "${GUI_DOMAIN}/${label}"
  /bin/launchctl bootstrap "${GUI_DOMAIN}" "${plist}" \
    || die "LaunchAgent를 시작하지 못했습니다: ${label}. 로그인한 GUI 사용자 세션에서 다시 실행하세요."
}

install_agents() {
  local verification_marker="${STATE_DIR}/.install-start-${CURRENT_UID}-$$"
  /usr/bin/touch "${verification_marker}"

  render_plist "${SHADOW_TEMPLATE}" "${SHADOW_PLIST}" shadow
  replace_agent "${SHADOW_LABEL}" "${SHADOW_PLIST}"

  if [[ "${KRX_INSTALL_DASHBOARD:-1}" == "1" ]]; then
    render_plist "${DASHBOARD_TEMPLATE}" "${DASHBOARD_PLIST}" dashboard
    replace_agent "${DASHBOARD_LABEL}" "${DASHBOARD_PLIST}"
  else
    /bin/launchctl bootout "${GUI_DOMAIN}/${DASHBOARD_LABEL}" >/dev/null 2>&1 || true
    /bin/rm -f "${DASHBOARD_PLIST}"
    info "대시보드는 KRX_INSTALL_DASHBOARD=0 설정에 따라 설치하지 않았습니다."
  fi

  verify_agents "${verification_marker}"
  /bin/rm -f "${verification_marker}"
}

verify_agents() {
  local verification_marker="$1"
  local attempt
  local status_json=""
  local dashboard_health=""
  local shadow_ready=0
  local dashboard_ready=0

  info "새 heartbeat와 로컬 대시보드 응답을 확인합니다."
  attempt=0
  while [[ "${attempt}" -lt 15 ]]; do
    attempt=$((attempt + 1))
    if [[ -f "${STATE_DIR}/status.json" \
      && "${STATE_DIR}/status.json" -nt "${verification_marker}" ]] \
      && /bin/launchctl print "${GUI_DOMAIN}/${SHADOW_LABEL}" >/dev/null 2>&1; then
      status_json="$(
        "${PYTHON}" -m krx_ai_trader.cli shadow status \
          --state-dir "${STATE_DIR}" 2>/dev/null || true
      )"
      if printf '%s' "${status_json}" | /usr/bin/grep -q '"healthy": true' \
        && printf '%s' "${status_json}" | /usr/bin/grep -q '"trading_enabled": false' \
        && printf '%s' "${status_json}" | /usr/bin/grep -q '"broker_calls_enabled": false'; then
        shadow_ready=1
        break
      fi
    fi
    /bin/sleep 1
  done

  if [[ "${shadow_ready}" != "1" ]]; then
    /bin/rm -f "${verification_marker}"
    die "shadow heartbeat 검증에 실패했습니다. 오류 로그를 확인하세요: ${LOG_DIR}/shadow.err.log"
  fi

  if [[ "${KRX_INSTALL_DASHBOARD:-1}" == "1" ]]; then
    attempt=0
    while [[ "${attempt}" -lt 15 ]]; do
      attempt=$((attempt + 1))
      dashboard_health="$(
        /usr/bin/curl --proto '=http' --silent --show-error --fail \
          --max-time 2 http://127.0.0.1:8765/healthz 2>/dev/null || true
      )"
      if printf '%s' "${dashboard_health}" | /usr/bin/grep -q '"service": "krx-shadow"' \
        && printf '%s' "${dashboard_health}" | /usr/bin/grep -q '"trading_enabled": false'; then
        dashboard_ready=1
        break
      fi
      /bin/sleep 1
    done
    if [[ "${dashboard_ready}" != "1" ]]; then
      /bin/rm -f "${verification_marker}"
      die "loopback 대시보드 검증에 실패했습니다. 오류 로그를 확인하세요: ${LOG_DIR}/dashboard.err.log"
    fi
  fi
}

print_result() {
  printf '\n'
  info "설치가 완료됐습니다. 실행 모드: bootstrap_only (전략·브로커·실제/KIS 주문 없음)"
  if [[ "${KRX_INSTALL_DASHBOARD:-1}" == "1" ]]; then
    info "대시보드: http://127.0.0.1:8765"
  else
    info "대시보드: 설치하지 않음 (KRX_INSTALL_DASHBOARD=0)"
  fi
  info "LaunchAgent 상태: launchctl print ${GUI_DOMAIN}/${SHADOW_LABEL}"
  info "heartbeat 상태: \"${PYTHON}\" -m krx_ai_trader.cli shadow status --state-dir \"${STATE_DIR}\""
  info "서비스 로그: tail -f \"${LOG_DIR}/shadow.out.log\""
  info "오류 로그: tail -f \"${LOG_DIR}/shadow.err.log\""
  if [[ "${KRX_INSTALL_DASHBOARD:-1}" == "1" ]]; then
    info "대시보드 로그: tail -f \"${LOG_DIR}/dashboard.out.log\""
  fi
  info "설정: ${SHADOW_CONFIG}"
  info "Slack webhook: ${SHADOW_ENV} 안의 KRX_SLACK_WEBHOOK_URL"
  info "제거: ${REPO_ROOT}/scripts/uninstall_mac_studio.sh"
}

main() {
  preflight_host
  prepare_directories_and_config
  find_uv
  sync_environment
  run_doctor
  install_agents
  print_result
}

main "$@"
