# KRX AI Trader

한국 주식용 **연구 → 누수 방지 백테스트 → 워크포워드 ML → 모의주문 원장**의
첫 버전입니다. 예전 `turtle-trading-automataion` 코드는 실시간 주문부터 시작해
주문접수/체결 혼동, 잔고 파싱 오류, 상태 유실 문제가 있었기 때문에 계승하지 않았습니다.

이 저장소는 현재 **실계좌 주문을 지원하지 않습니다.** 수익을 보장하는 시스템이 아니라,
아이디어가 거래비용과 표본 밖 검증을 통과하는지 반증하기 위한 기반입니다.

## 구현 범위

```text
Strict dual-source daily OHLCV
        │
        ├── Data quality gates
        │
        ├── 10 deterministic strategies ──► Rule ensemble
        │                                      │
        └── Close-time features ──► Walk-forward ML meta filter
                                               │
                                    Next-session-open backtest
                                               │
                              Cost / tax / liquidity / limit checks
                                               │
                                  Durable paper order/fill ledger
```

- KOSPI/KOSDAQ 현금주식, 롱온리, 일봉
- `t`일 종가 정보로 계산하고 `t+1` 거래일 시가부터 체결
- 2021–2026 연도별 매도세, 양방향 수수료·슬리피지
- 20일 평균 거래대금의 1% 참여 한도
- 가격 변동으로 한도를 넘긴 비중은 다음 시가에 매도 축소하고, 체결 제한으로 남은
  불가피한 위반 일수는 성과 CSV에 기록
- 전일 종가 대비 상·하한가 부근에서 시작한 종목의 불리한 방향 시가 체결 차단
- 주문 `ACCEPTED`와 실제 `FILLED`를 분리한 SQLite 모의 원장
- stale quote·broker 불일치·미확인 주문·일손실·drawdown을 차단하는 결정론적 risk gate
- KIS 가상투자 전용 어댑터; production 호스트 코드 없음

## 10개 규칙 전략

| ID | 전략 | 기본 규칙 |
|---|---|---|
| `turtle_s1` | Turtle System 1 | 이전 20일 고가 돌파 / 이전 10일 저가 이탈 |
| `turtle_s2` | Turtle System 2 | 이전 55일 고가 돌파 / 이전 20일 저가 이탈 |
| `dual_ma` | 이중 이동평균 | SMA50 > SMA200 |
| `absolute_momentum` | 절대 모멘텀 | 126일 수익률 양수 + SMA200 상단 |
| `cross_sectional_momentum` | 횡단면 모멘텀 | 12-1개월 수익률 상위 20%, 월간 |
| `bollinger_rsi_reversion` | 평균회귀 | 이전 Bollinger 하단 + RSI 과매도, 평균 회복 청산 |
| `atr_volatility_breakout` | ATR 변동성 돌파 | 이전 20일 고가 + 0.5 ATR 돌파 |
| `price_volume_breakout` | 가격·거래량 돌파 | 이전 20일 고가 + 평균 거래량 1.5배 |
| `low_volatility_risk_parity` | 저변동성 위험배분 | 60일 역변동성 월간 가중 |
| `dual_momentum_rotation` | 듀얼 모멘텀 로테이션 | 12개월 절대·상대 모멘텀 상위 3개 |

Turtle 원형의 장중 stop/pyramid를 일봉 수정주가에서 정밀하게 재현했다고 주장하지 않습니다.
이 버전은 한국 현금주식용 **종가 확인·다음 시가 체결 변형**이며, 채널에는 현재 봉이
들어가지 않습니다. 장중 `0.5N` 증액과 `2N` stop은 원시 체결 데이터 기반 이벤트 엔진
단계에서 추가합니다.

## ML의 역할

ML은 새 종목을 마음대로 고르지 않습니다. 10개 규칙 전략이 만든 후보만 대상으로
`거래 / 기권` 확률을 계산해 후보를 제외하고 상대비중·순위를 조정합니다. 활성 후보가
남으면 포트폴리오 allocator가 다시 총 노출 한도까지 배분하므로, confidence 자체가
현금 비중을 연속적으로 늘리는 구조는 아닙니다.

- 행 단위: `종목 × 신호일`
- 목표: 주간 결정 다음 시가 진입 후 다음 주간 결정의 다음 시가까지 시장초과수익이
  비용 buffer를 넘는지
- 모델: 정규화 Logistic Regression 기준선 + HistGradientBoosting
- 분할: 날짜 기준 rolling walk-forward
- 최소 학습: 504거래일
- label horizon purge + 5거래일 embargo
- 개발 구간은 21거래일마다 재학습
- 마지막 252거래일은 사전 구간 데이터로 한 번 학습한 모델을 고정해 평가
- 고정 random seed와 모델/feature/config 메타데이터 저장

이 역사 평가 구간은 구현 감사 중 이미 확인됐으므로 더 이상 미관측 홀드아웃이 아닙니다.
실전 승격 판단에는 이후 새 shadow 데이터가 필요합니다.

## 빠른 실행

Python 3.11–3.13과 [`uv`](https://docs.astral.sh/uv/)가 필요합니다. Mac Studio
설치기는 재현성을 위해 Python 3.12를 고정합니다.

```bash
uv sync --all-extras
uv run pytest
uv run krx-ai-trader research
```

데이터를 다시 받으려면:

```bash
uv run krx-ai-trader research --refresh-data
```

결과는 기본적으로 `artifacts/latest/`에 생성됩니다.

- `report.md`: 실행 결과와 주요 caveat
- `strategy_metrics_all_oos.csv`: 전체 표본 밖 구간
- `strategy_metrics_frozen_test.csv`: 고정 모델로 본 마지막 약 252거래일
- `ml_oos_predictions.parquet`: 각 fold의 표본 밖 확률
- `ml_folds.csv`: 날짜 분할과 학습 표본 수
- `equity_curves.png`, `risk_return.png`
- `data_quality.json`, `summary.json`

성과 CSV의 `annual_turnover`는 매수·매도 절대 비중을 모두 더한 L1 gross turnover의
일평균에 252를 곱한 값입니다.

재현 가능한 분석 노트북:

```bash
uv run jupyter nbconvert \
  --execute --to notebook --inplace notebooks/01_five_year_research.ipynb
```

## Mac Studio 원클릭 설치

전용 Mac Studio에서는 저장소를 clone한 뒤 Finder에서
[`Install-Mac-Studio.command`](Install-Mac-Studio.command)를 더블클릭합니다.
터미널에서는 같은 설치기를 다음처럼 실행할 수 있습니다.

```bash
./scripts/install_mac_studio.sh
```

설치기는 로그인 사용자 전용 LaunchAgent 두 개를 구성합니다.

- `com.hypark5540.krx-shadow`: SQLite heartbeat와 선택적 Slack outbox
- `com.hypark5540.krx-dashboard`: `http://127.0.0.1:8765` 읽기 전용 상태 화면

현재 설치 모드는 `bootstrap_only`로 강제되며 전략 계산, KIS 가상주문, 실계좌
주문을 전혀 실행하지 않습니다. Mac Studio에서 이어서 개발할 때는
[`AGENTS.md`](AGENTS.md), [`Mac Studio 인수인계 문서`](docs/MAC_STUDIO_HANDOFF.md),
[`shadow 아키텍처`](docs/SHADOW_ARCHITECTURE.md)를 먼저 읽으십시오.

## 기존 TurtleTrader 5년·1년 재현

예전 `turtle-trading-automataion`의 실제 실행 경로를 별도 일봉 이벤트 엔진으로
재구성한 성적표를 재현할 수 있습니다. 20일 고점 진입, 20일 저점/2ATR 청산, 현금 1% 위험,
종목당 현금 10% 목표상한, 최대 4종목 규칙을 사용합니다. 원본의 최소 1주 규칙이
목표상한보다 우선하므로 고가주는 실제 진입비중이 10%를 넘을 수 있습니다.

```bash
uv run python scripts/run_legacy_turtle_research.py --refresh-data
uv run python scripts/build_legacy_turtle_notebook.py
uv run jupyter nbconvert \
  --execute --to notebook --inplace notebooks/02_legacy_turtle_backtest.ipynb
```

주 결과는 보유종목이 동적 워치리스트에서 빠져도 청산까지 계속 감시하는
`legacy_fixed_30`입니다. 기존 코드의 감시 누락까지 보존한 `legacy_as_written_30`은
구현 결함의 영향을 보여주는 감사용 비교값이며 전략 성과로 채택하지 않습니다.

- `artifacts/legacy_turtle/report.md`:
  핵심 수치와 가정
- `artifacts/legacy_turtle/scorecard.csv`:
  5년·1년 fresh-start와 마지막 1년 carry-state
- [`notebooks/02_legacy_turtle_backtest.ipynb`](notebooks/02_legacy_turtle_backtest.ipynb):
  데이터 품질, 원장 대사, 자산곡선과 낙폭을 포함한 실행형 분석

`artifacts/` 아래 결과는 데이터·모델과 함께 재현 가능한 로컬 산출물이므로 Git에서
제외됩니다. 위 두 경로는 명령 실행 후 생성됩니다.

교차소스 감사와 원주가 민감도까지 포함한 strict 재검증은 다음처럼 재현합니다.

```bash
uv run python scripts/run_legacy_turtle_research.py \
  --refresh-data --output-dir artifacts/legacy_turtle_strict
uv run python scripts/build_legacy_data_quality_notebook.py
uv run jupyter nbconvert --to notebook --execute \
  notebooks/03_legacy_data_quality_audit.ipynb \
  --output 03_legacy_data_quality_audit.ipynb --output-dir notebooks
uv run python scripts/build_legacy_data_quality_artifact.py
```

- `artifacts/legacy_turtle_strict/data_quality_artifact.json`:
  데이터 보강 방법, 수정 전·후 성과와 한계를 묶은 검증 완료 보고서 artifact
- `artifacts/legacy_turtle_strict/report.md`:
  핵심 결과와 제한사항을 바로 읽을 수 있는 Markdown 보고서
- `artifacts/legacy_turtle_strict/scorecard.csv`:
  strict 수정 OHLC 주 결과와 원주가 가격축 민감도
- [`notebooks/03_legacy_data_quality_audit.ipynb`](notebooks/03_legacy_data_quality_audit.ipynb):
  소스 등급·월별 개입·성과 대사 assertion을 포함한 실행형 감사

## 데이터와 해석 한계

기본 실행은 Yahoo와 네이버 fchart의 전 종목·전 기간을 날짜별로 대사합니다.
정규화에는 같은 기업행사 구간의 과거 중첩일만 사용하며, 두 정상 소스의 가격이
허용범위를 벗어나면 해당 종목·거래일을 strict 데이터에서 격리합니다. Yahoo의
0거래량 보합 placeholder는 네이버에 실제 거래가 있으면 복구하고, 양쪽 모두
비거래이면 제거합니다. 원시 OHLC와 수정 OHLC를 함께 보존하고 전체 판정은
`source_audit.parquet`에 남깁니다. 변환 전 Yahoo JSON과 Naver XML은
content-addressed raw snapshot으로 보존하고, raw·strict bars·source audit의
SHA-256을 metadata에서 검증합니다.

`data_quality.json`의 자동 품질판정과 `summary.json`의 연구 결과 공유 판정은
의도적으로 분리합니다. 공식 거래정지 달력으로 확인되지 않은 종목별 결측이 있으면
자동 상태는 `needs_revision`을 유지합니다. 시뮬레이터가 결측일 거래를 금지하고
직전 평가가를 이월해 계산 가능한 경우에만 연구 결과를 `share_with_caveats`로
표시합니다.

이 fallback도 공식 KRX point-in-time 원장은 아닙니다. KRX Data Marketplace에서
일별매매정보 활용 승인을 받은 뒤 `KRX_OPENAPI_AUTH_KEY`를 설정하면, 공식 원주가
스냅숏을 날짜별 원문과 SHA-256으로 보관할 수 있습니다.

```bash
uv run python scripts/fetch_official_krx_daily.py \
  --start 2021-02-19 --end 2026-07-19
```

공식 KRX 키가 없는 현재 fallback에는 다음 한계가 있습니다.

- 현재 생존 종목 25개 고정 표본이라 상장폐지 종목이 빠지는 생존편향
- Yahoo·네이버가 함께 틀린 행과 사후 정정 이력은 탐지 불가
- 개별 VI, 거래정지, 관리종목, 호가 잔량과 부분체결 순서 부재
- 주 결과는 수정 OHLCV 총수익 근사이며, 원본 KIS의 원주가 요청은 별도
  가격기준 민감도로만 제공
- 5년은 전략 10개와 ML을 동시에 비교하기에 짧은 표본
- `artifacts/latest`는 아직 staging 후 원자 교체가 아니라 순차 기록이므로 중도 실패한
  실행은 재실행해 한 세대로 맞춰야 함
- 상·하한가 근사로 차단된 주문 시도는 체결 거래표에 별도 audit row로 남지 않음

실전 후보 평가에는 KRX Open API/정보데이터시스템의 2010년 이후 point-in-time
유니버스, 상장폐지 포함 종목 master, 원시 OHLCV, 기업행사, 거래정지 이력이 필요합니다.
데이터 라이선스와 재배포 조건도 별도로 확인해야 합니다.

## 한국 시장 가정

설정 파일 [`configs/research.yaml`](configs/research.yaml)은 매도세를 유효일자별로
관리합니다.

| 기간 | KOSPI 총 매도 부담 | KOSDAQ |
|---|---:|---:|
| 2021–2022 | 0.23% | 0.23% |
| 2023 | 0.20% | 0.20% |
| 2024 | 0.18% | 0.18% |
| 2025 | 0.15% | 0.15% |
| 2026– | 0.20% | 0.20% |

증권사 수수료는 계좌·채널별로 달라 설정값이며, 기본값은 편의 가정입니다.
비교지수인 KODEX 200은 ETF로 분류해 증권거래세를 0으로 처리하고 수수료·슬리피지만
반영합니다.

KRX 공식 가이드상 정규장은 09:00–15:30, 거래단위 1주, 일반 가격제한폭 ±30%,
결제는 T+2입니다. NXT와 KRX의 거래 세션은 같지 않으므로 본 연구의 “종가”는 KRX
15:30 종가로 한정합니다.

## 모의주문 원장

`PaperLedger`는 같은 `idempotency_key`의 재시도를 한 주문으로 유지합니다. 주문 접수만으로
포지션을 바꾸지 않고, `record_fill()`로 부분/완전체결이 들어온 뒤에만 포지션이 바뀝니다.
KIS 어댑터도 응답을 `KISOrderAcknowledgement`로만 반환합니다.

실계좌로 가기 전 최소 요건:

1. 공식 point-in-time 데이터로 동일 결과 재현
2. 주문·체결·잔고 reconciliation 및 재시작 replay
3. stale quote, 일손실, drawdown, 중복주문 kill switch
4. 최소 60거래일 shadow/paper 관찰
5. 별도 사용자 승인과 소액 canary

## 주요 근거

- [KRX 한국 주식시장 거래 가이드](https://global.krx.co.kr/contents/GLB/01/0109/0109000000/guide_to_trading_in_the_korean_stock_market.pdf)
- [KRX 가격제한·기준가격](https://global.krx.co.kr/contents/GLB/06/0602/0602010201/GLB0602010201T6.jsp)
- [KRX 변동성완화장치(VI)](https://global.krx.co.kr/contents/GLB/06/0602/0602020204/GLB0602020204T7.jsp)
- [KRX Open API 서비스](https://openapi.krx.co.kr/contents/OPP/INFO/service/OPPINFO004.cmd)
- [2026 증권거래세 시행 법령](https://www.law.go.kr/LSW/lsInfoP.do?ancYnChk=0&chrClsCd=010202&efYd=20260102&lsiSeq=280901&urlMode=lsInfoP)
- [KRX ETF 세금 안내](https://regulation.krx.co.kr/contents/RGL/03/03060105/RGL03060105.jsp)
- [한국투자증권 공식 Open API 예제](https://github.com/koreainvestment/open-trading-api)
- [Original Turtle Rules](https://www.tradingblox.com/originalturtles/originalturtlerules.pdf)
- [Backtest overfitting 연구](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2308659)
