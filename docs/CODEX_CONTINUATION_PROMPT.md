# Codex continuation prompt for the Mac Studio

This file is the portable project memory for starting a fresh Codex session on the
dedicated Mac Studio. It contains no credentials or machine-specific secret values.

## Terminal bootstrap

On a new Mac Studio:

```bash
mkdir -p ~/Projects
cd ~/Projects
git clone git@github.com:hypark5540/ai-stock-trading.git
cd ai-stock-trading
./Install-Mac-Studio.command
```

Start Codex from the repository root after the installer succeeds.

## Paste this into the first Codex prompt

```text
이 저장소는 한국 주식 연구·shadow trading 프로젝트다. 이전 작업을 새로 시작하지
말고, 저장소에 기록된 상태에서 그대로 이어서 진행해줘.

먼저 다음 파일을 처음부터 끝까지 읽고 그 지시를 현재 프로젝트 메모리로 사용해:
- AGENTS.md
- docs/MAC_STUDIO_HANDOFF.md
- docs/SHADOW_ARCHITECTURE.md
- README.md

현재 안전 경계:
- 현재 실행 가능 모드는 bootstrap_only뿐이다.
- 설치된 shadow worker는 heartbeat, SQLite WAL 상태, Slack outbox만 담당한다.
- 전략 신호, 내부 모의체결, KIS 가상주문, 실계좌 주문은 아직 연결되지 않았다.
- internal_shadow runtime 경로에서는 KISPaperClient를 import하거나 호출하지 말고,
  production KIS host나 live mode를 추가하지 마라.
- ML 승격은 rejected_research_only 상태이므로 주문 결정에 사용하지 말고
  observer-only로 유지한다.
- dashboard는 계속 127.0.0.1에만 bind한다.
- shadow.env, webhook, KIS 키, 계좌번호, token을 출력·로그·git stage하지 마라.

첫 단계는 읽기 전용으로 현재 설치와 git 상태를 확인해:
1. git status -sb와 git log -3 --oneline
2. launchctl의 com.hypark5540.krx-shadow 및
   com.hypark5540.krx-dashboard 상태
3. http://127.0.0.1:8765/healthz
4. shadow doctor와 shadow status
5. uv sync --all-extras --frozen, uv run pytest, uv run ruff check .

secret 파일의 내용은 확인하거나 출력하지 말고 doctor 결과만 사용해. 설치가 아직
안 됐거나 불완전하면 ./Install-Mac-Studio.command를 실행하고 bootstrap_only
상태가 healthy가 될 때까지 먼저 복구해.

기준선이 정상이라면 다음 목표인 internal_shadow 1단계를 구현해:
- KRX 휴장일과 Asia/Seoul을 명시적으로 처리하는 session/calendar 경계
- 확정된 t일 종가 데이터만 봉인하고 t+1 거래일 시가에 합성 체결하는 멱등 상태기계
- 전략 버전·설정 hash·as_of·입력 데이터 hash가 포함된 불변 decision record
- 현금, 포지션, 수수료, 슬리피지, 매도세, 실현/미실현손익, 일별 NAV 원장
- 보유량 초과 매도·중복 decision/fill·stale 데이터·재시작 replay를 차단하는 제약
- 기존 PreTradeRiskGate를 우회할 수 없도록 한 단일 실행 경계
- Turtle, rule ensemble, ML observer, KODEX 200 benchmark를 서로 분리한 shadow book
- domain event와 Slack transactional outbox 연결. webhook은 at-least-once이므로
  stable event ID로 드문 중복을 식별
- shadow run --once/status/dashboard에 포트폴리오 상태를 노출하되 조회는 읽기 전용
- 휴장, 데이터 미확정, crash/restart, 중복실행, stale quote, 비용·세금, Slack 재시도
  end-to-end 테스트

구현 원칙:
- 현재 연구용 run_research()를 매일 통째로 돌리지 말고, as-of 안전한 작은 신호 API를
  분리한다.
- internal_shadow에서는 브로커 주문 HTTP 요청이 0건임을 테스트로 증명한다.
- 기존 사용자 변경을 보존하고, 관련 없는 파일은 수정하지 않는다.
- 실행 중 발견한 데이터/설계 한계는 숨기지 말고 fail-closed로 처리한다.
- 변경 후 전체 테스트, Ruff, package build, shadow doctor/run-once/dashboard smoke를
  검증한다.
- KIS virtual이나 live 단계로 자동 승격하지 않는다. 그 단계는 별도 사용자 승인과
  안전 리뷰가 필요하다.

먼저 현재 설치·git·테스트 기준선의 결과를 짧게 알려준 뒤, 안전한 범위 안에서
internal_shadow 구현을 계속 진행해. 완료 시 변경 파일, 검증 결과, 남은 위험과 다음
승격 조건을 보고해.
```

## Short prompt

When the repository memory is already loaded, this shorter prompt is sufficient:

```text
AGENTS.md와 docs/CODEX_CONTINUATION_PROMPT.md를 기준으로 Mac Studio의
bootstrap_only 설치·doctor·health·테스트를 먼저 검증하고, KIS 호출 없이
internal_shadow 1단계 구현을 이어서 진행해줘. secret은 읽거나 출력하지 말고,
ML은 observer-only, dashboard는 loopback-only, 모든 실패는 fail-closed로 처리해.
```
