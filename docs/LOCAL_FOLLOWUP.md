# Analysis 4 · 추출형 압축에서 Q0와 Q17의 길이 맞추기

**실험 질문**　같은 문서에서 비슷한 길이를 사용해도 가설 17개를 미리 본 추출형 압축이 판단에 필요한 근거를 더 잘 보존하는가?

[공개 결과 보고서](../results/analysis4/report.md) · [모델 없이 표 검증](#verify) · [실행 순서](#start) · [방식과 결과표](#results) · [중단 후 재개](#resume) · [선택 실험](#options) · [기존 결과와 수동 검토](#existing)

<a id="verify"></a>

## 공개된 결과만 검증하기

저장소 전체를 내려받고 `README.md`가 있는 폴더에서 PowerShell을 연다. Python 3.11과 NumPy만 있으면 된다. 이 단계는 모델·GPU·공식 데이터 재다운로드가 필요 없다. 기존 실험용 가상환경이 있으면 마지막 줄만 실행한다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6
.\.venv\Scripts\python.exe verify_results.py
```

[검증 코드](../verify_results.py)는 [공개 파일 목록](../results/manifest.json)의 SHA-256, Analysis 4의 Test 입력·설정, 476개 압축 길이 기록, 595개 문맥 해시와 10,115개 판단 기록을 대조한다. 원문 단위 번호와 위치로 문맥을 확인하고 저장된 길이·예측에서 성능표와 신뢰구간 등을 임시 폴더에 다시 계산한다. 이전 결과의 Q8 변화량 차이·자연 길이 지표·앞배치 집계·생성형 자동 점검도 대조한다. 검증이 끝나면 임시 파일은 지워진다. 새 모델 추론이나 토큰 재측정은 하지 않는다.

실험 로그의 `numeric checks: False`는 길이 매칭률 90% 목표에 미달했다는 진단이다. 검증이 성공하면 마지막에 `tables verified`와 `generation flags verified`가 표시된다. CSV의 줄바꿈·인코딩이 바뀌면 해시가 달라지므로 원본을 그대로 사용한다.

<a id="start"></a>

## 1. 실행 순서

처음부터 모델을 실행하려면 [Python·CUDA 환경](REPRODUCIBILITY.md#environment), [데이터 감사와 전처리](REPRODUCIBILITY.md#prepare), [고정 리비전과 모델 다운로드](REPRODUCIBILITY.md#models)를 순서대로 진행한다. 위에서 NumPy만 설치했다면 전체 의존성도 설치한다. 이미 같은 환경을 사용 중이면 기존 가상환경을 유지한다.

- 새 Test는 저장소의 [검수된 119문서](../results/dataset.json)를 SHA-256으로 확인한 뒤 읽는다. Dev 61문서는 `prepared/dev.json`을 사용하며, 없으면 `prepared/dataset.json`에서 분리한다. 로컬 전처리 결과로 공개 Test의 제외 결정을 자동 변경하지 않는다.
- 모델 잠금은 저장소의 [모델 리비전](model_revisions.json)을 `model_lock.json`으로 복사한다. 같은 캐시가 준비돼 있다면 전체 모델을 다시 받을 필요가 없다.
- IDE에서 프로젝트 루트의 PowerShell 터미널을 사용한다. 실행기는 `runs/paired_*`에 결과를 저장하며 이전 Main의 판단·압축 결과를 가져오지 않는다. 다른 단계의 실험을 끝내야 하는 선행 조건은 없다.

```powershell
.\.venv\Scripts\python.exe run_followup.py test --step plan
.\.venv\Scripts\python.exe run_followup.py check
```

정상 계획은 119문서, 압축 476건, 판단 기록 10,115건이다. `check`는 CUDA와 모델 캐시·토크나이저·입력 길이를 검사한다.

### ① 짧은 Dev 점검

```powershell
.\.venv\Scripts\python.exe run_followup.py dev
```

Qwen3 원문 길이 기준으로 짧은 문서·중간 길이·가장 긴 문서 3개에서 각 4조건을 실행한다. 현재 표본은 `dev:456`, `dev:63`, `dev:73`이고 압축은 12건이다. Dev에서 Qwen3은 토큰 수 측정에만 사용하며 판단 정확도는 계산하지 않는다.

```powershell
Get-Content .\runs\paired_dev_30pct_3docs_tol5\results\diagnostics.json -Raw -Encoding UTF8
Import-Csv .\runs\paired_dev_30pct_3docs_tol5\results\length_pairs.csv | Format-Table -AutoSize
```

같은 폴더의 `ranking_review.md`에서 모델이 선택한 순서와 최종 원문 순서를 확인한다. 일부 문장만 반환하는 것은 정상이다. 후보가 너무 적은지, 대부분 ID 오름차순인지, 빈 선택이 많은지도 확인한다.

### ② 전체 Dev 점검과 설정 확정

```powershell
.\.venv\Scripts\python.exe run_followup.py dev --documents 61
```

61문서 × 4조건을 새로 압축한다. ①의 12건도 독립적으로 다시 생성한다.

```powershell
Get-Content .\runs\paired_dev_30pct_61docs_tol5\results\diagnostics.json -Raw -Encoding UTF8
```

- `numeric_checks_passed`는 전체 압축 실패율이 1% 이하이고, 일반·보존 우선 각각 전체 문서의 90% 이상에서 길이가 맞았을 때 참이다. 예산 초과는 즉시 오류로 처리한다.
- `failure_rate`와 각 조건의 `failures`를 함께 확인한다. `normalized_records`는 ID 표기를 변환한 응답 수다. `empty`는 빈 응답 목록, `no_unit_fits`는 후보가 있어도 하나도 들어가지 않은 경우다.
- `ascending_rate`는 서로 다른 ID를 2개 이상 선택한 응답 중 오름차순 비율이다. 높으면 `ranking_review.md`를 직접 읽어 의미상 우선순위가 반영됐는지 살펴본다. 오름차순 비율만으로 중요도 판단을 확정할 수 없다.
- 수치 기준에 미달하거나 순서가 부적절하면 Test 전에 Dev에서 원인을 검토한다. 기준과 선택 이유를 기록한 후 설정을 고정한다. 이 점검은 실행자에게 결과를 알려 주며 Test를 자동으로 시작하지 않는다.

### ③ Test

공개 실행의 [전체 Dev 진단](../results/analysis4/dev/diagnostics.json)에서 압축 실패는 1/244건, 매칭은 일반 36/61·보존 우선 45/61이었다. 90% 목표에 못 미쳤지만 문장 단위 선택을 유지하고 한계로 명시하기로 했다. 상한 30%, 허용오차 5%를 바꾸지 않고 다음 명령을 실행했다.

```powershell
.\.venv\Scripts\python.exe run_followup.py test
```

| 순서 | 새로 실행할 작업 | 기록 수 |
| --- | --- | ---: |
| 1 | Original 원문 119문서 × 17개 가설 판단 | 2,023 |
| 2 | 추출형 두 방법 × Q0·Q17 × 119문서 압축 | 476 |
| 3 | 압축한 네 조건 × 119문서 × 17개 가설 판단 | 8,092 |
| 4 | 동일 문항 및 길이 매칭 결과 분석 | 판단 합계 10,115 |

단계마다 GPU 모델을 별도 프로세스에서 불러온다. 압축이 실패한 문서는 같은 조건의 17문항을 오답으로 남기므로 실제 판단 호출 수는 줄어들 수 있다. Qwen2.5-7B-Instruct와 Qwen3-8B에 기존 NF4 4비트, bfloat16, greedy, 긴 입력의 헤드별 메모리 처리 설정을 유지한다.

<a id="results"></a>

## 2. 방법과 결과 읽기

**일반과 보존 우선 각각에서 Q0와 Q17을 짝지어 비교한다.** 보존 우선은 의무 주체·조건·예외·부정·논리 연결어·적용 범위에 우선순위를 부여한다. Q17은 가설 17개를 한꺼번에 추가한다. 두 방법 모두 문서마다 압축한 문맥 하나로 17개 가설을 하나씩 판단한다. 정답과 근거는 프롬프트에서 제외한다.

1. Main의 추출 지시에 선택한 ID를 중요도 내림차순으로 반환하는 요구를 더한다. 출력 예시는 `[8, 3, 12, 5]`이다. 문장 전체의 순위, 점수, 길이 목표를 요구하지 않는다.
2. 정수 `3`, 문자열 `"3"` 및 `"[3]"`는 같은 유효 ID로 정규화한다. 중복은 첫 등장만 유지한다. 문장이 섞인 출력, 깨진 JSON, 실수·불리언, 없는 ID는 실패로 기록한다. 임의 추정·재생성은 하지 않는다.
3. 후보 문장 전부를 원문 순서로 복원하고 빈 줄로 연결한다. Qwen3 토크나이저로 프롬프트와 ID를 제외한 문맥 자체의 길이를 잰다.
4. 기본 상한은 원문 토큰 수의 30%를 내림한 정수다. **짝별 공통 목표는 상한, Q0 후보 길이, Q17 후보 길이 중 최솟값**이다. 예컨대 원문 2,000토큰, 후보 1,200·450토큰이면 상한은 600이고 두 조건의 실제 목표는 450이다. 일반과 보존 우선의 공통 목표는 다를 수 있다.
5. 선택한 우선순위대로 문장 전체를 넣어 본다. 매번 원문 순서로 정렬하여 재측정하고 넘치면 그 문장만 건너뛴다. 문장 절삭, 미선택 문장 추가, 반복으로 채우기를 하지 않는다. 하나의 후보도 들어가지 않으면 빈 문맥으로 판단하고 매칭에서 제외한다.
6. 한쪽이 실패하거나 `[]`이면 공통 목표를 비워 둔다. 유효한 상대편은 원래 30% 상한으로 처리한다. `[]`는 빈 문맥으로 판단하고 압축 실패와 구분한다. 두 경우 모두 전체 문서 통계에는 남지만 길이 매칭 보조 분석에는 들어가지 않는다.

기본 매칭 기준은 양쪽 모두 공통 목표의 95~100%를 쓰고 두 길이 차이가 공통 목표의 5% 이내인 것이다. 5%는 원문 길이 기준의 5%p와 다르다. 목표 450토큰이면 428~450토큰이 허용 범위다. 짝마다 공통 목표가 달라지므로 모든 결과를 30% 보존율로 해석할 수 없다.

### 기본 Test 결과 폴더

`runs/paired_test_30pct_119docs_tol5/results/`에서 확인한다. 공개본은 [results/analysis4](../results/analysis4/)에 있다.

| 파일 | 확인할 내용 |
| --- | --- |
| `metrics.csv` | 새 Original과 네 압축 조건의 Accuracy, Macro-F1, 길이·보존율, 압축·판단 시간, 실패율 및 추출형 GEPR |
| `question_effects.csv` | Q17−Q0 정확도와 Macro-F1의 차이·95% 신뢰구간, 동일 문항 GEPR 차이. `all`이 주 분석이다. `matched`는 길이를 맞춘 문서가 있을 때만 출력한다. |
| `lengths.csv` | 후보 길이, 30% 상한, 공통 목표, 적용 상한, 최종 길이 및 정규화·중복·오름차순 여부 |
| `length_pairs.csv` | 방법별 두 후보 길이와 공통 목표, 최종 길이·차이 및 매칭 불가 사유 |
| `evidence_errors.csv` | 근거 전체·일부·온전한 구절 없음으로 구분한 오답과 원문 정답→오답 |
| `predictions.csv` | 새 Original 포함 전체 예측, Gold, GEPR, 길이 매칭 여부 |
| `diagnostics.json`, `analysis.json` | 기술 진단, 실제 적용 기준과 신규 결과 출처 |

로컬 실행 폴더에만 있는 `selections.jsonl`과 본문 포함 `contexts.jsonl`은 공개 검증에 쓰지 않는다. 결과 폴더 한 단계 위의 `manifest.json`에 코드 해시·모델·환경·설정·프롬프트 예시를 기록한다. `selections.jsonl`에는 `generation.text`와 원시 응답, 정규화 목록, 중복 제거 순서가 들어간다. `contexts.jsonl`의 `kept_by_importance`는 예산 안에 남긴 중요도 순서, `selected_ids`는 판단에 쓴 원문 순서다.

비율은 소수로, 시간은 모델 로딩을 제외한 초 단위로 기록한다. GEPR은 주석 근거 전체 구절 중 온전히 포함된 구절의 비율을 문항별로 계산한 값이다. 두 조건의 변화량에는 양쪽 모두 유효하고 근거가 있는 동일 문항만 사용한다. 문서 단위로 같은 17문항을 함께 복원추출해 10,000회 계산하며 시드는 42다. Main과의 차이에는 선택 순서 지시도 영향을 줄 수 있다.

<a id="resume"></a>

## 3. 중단 후 재개

**새 실행 도중 중단된 경우 똑같은 명령을 다시 입력한다.** 응답 하나를 받을 때마다 저장하므로 Q0까지 끝났다면 Q17부터 이어갈 수 있다. 완료된 단계는 모델을 다시 불러오지 않는다. 실행 도중 파일을 편집하지 않는다. 설정·소스·데이터·환경이 바뀌면 결과를 섞어 쓰지 않는다.

단계별로 진행할 때는 아래를 사용한다. 위의 `test`를 사용했다면 별도로 실행할 필요가 없다.

```powershell
.\.venv\Scripts\python.exe run_followup.py test --step original
.\.venv\Scripts\python.exe run_followup.py test --step compress
.\.venv\Scripts\python.exe run_followup.py test --step diagnose
.\.venv\Scripts\python.exe run_followup.py test --step judge
.\.venv\Scripts\python.exe run_followup.py test --step analyze
```

다음은 모델 추론 없이 환경·계획·합성 응답을 점검하는 명령이다.

```powershell
.\.venv\Scripts\python.exe run_followup.py check
.\.venv\Scripts\python.exe run_followup.py test --step plan
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_followup.py -v
```

`check`는 `runs/paired_checks/`에 진단을 기록한다. 전체 모델의 최대 VRAM 사용량은 실제 실행에서 확인한다. 오류 상세가 필요하면 `run_followup.py --debug dev`처럼 명령 앞에 `--debug`를 붙인다.

<a id="options"></a>

## 4. 선택 실험

`followup.toml`에서 상한·허용오차·ID 정규화와 점검 기준을 관리한다. `config.toml`에는 기존의 모델과 디코딩 설정이 있다. 실행 시 `--percent`와 `--tolerance`를 쓰면 해당 값을 우선 적용한다. Dev와 Test에 같은 설정을 준다. 아래는 선택 사항이다.

| 옵션 | 범위 |
| --- | --- |
| `test --documents 30` | 시드 42로 고른 30문서에서 압축 120건과 Original 포함 판단 2,550건을 새로 실행한다. |
| `test --percent 20` | 20% 상한을 쓰려면 먼저 Dev에서 확인한다. |
| `test --tolerance 10` | 허용오차를 공통 목표의 10%로 설정한다. |
| `q8 --seed 43` | 별도 Analysis 1 반복에서만 과거 Q0·Q17을 참조한다. 자연 길이로 압축 476건과 판단 8,092건을 실행한다. |
| `q8 --seed 43 --naive-only` | 생성형 일반만 반복한다. 압축 119건과 판단 2,023건이다. |

Q8 반복은 가설 배정 시드만 바꾸며 이번 Analysis 4와 독립적으로 실행한다. 각 가설을 56문서에 제공하고 63문서에서 숨긴다. `runs/q8_seed43/assignment.json`에 배정을 기록한다.

<a id="existing"></a>

## 5. 기존 결과와 수동 검토

아래 명령은 기존 자연 길이 결과를 읽어 `runs/followup_existing/`에 표와 검토 양식을 만든다. 모델 추론은 하지 않으며 기존 코드의 환경 확인을 위해 `model_lock.json`이 필요하다. 이 검토 양식의 180건은 아직 사람의 오류 판정이 끝나지 않았다.

```powershell
.\.venv\Scripts\python.exe run_followup.py existing
```

- `natural_metrics.csv`에서 Original 및 Q0·Q8·Q17의 성능, 길이, 시간, 실패율과 추출형 GEPR을 함께 확인한다.
- `front_metrics.csv`에는 Gold 근거 앞배치 실험을 따로 정리했다. 자연 순서와 실행 GPU가 다르므로 주의한다.
- `difference_of_changes.csv`와 `subset_effects.csv`는 기존 Q8 시드 42 기준이다.
- `review/read.html`을 브라우저로 열고 원문과 요약을 대조한다. 시드 42로 뽑은 같은 30문서를 생성형 두 방법과 Q0·Q8·Q17에 공통 사용한 180건이다. 방법 이름과 정답은 표시하지 않는다.
- `review/review.csv`에서 같은 번호에 오류가 있으면 1, 없으면 0을 기록한다. `hallucination`은 원문에 없는 사실 추가, `repetition`은 불필요한 반복, `truncation`은 미완결 출력, `omission`은 주요 조건 등의 누락, `distortion`은 의미·범위 변경이다. 중복 표시할 수 있고 미검토 항목은 비워 둔다.
- CSV를 UTF-8로 저장한 뒤 위 명령을 다시 실행하면 기존 검토 입력은 보존하고 다섯 항목을 모두 채운 행만 `review/review_summary.csv`에 집계한다. `review/key.csv`는 검토 후 확인한다. 이 표본은 기존 자연 길이 출력이므로 길이 강제가 오류를 늘렸다는 근거로 쓸 수 없다.

## 저장 기록과 공개 범위

로컬의 `runs/paired_test_30pct_119docs_tol5/`가 재개용 실행 기록이다. 공개본의 [문맥 색인](../results/analysis4/context_index.jsonl)에는 단위 번호·문자 범위·문맥 해시를 보관했다. 계약서 본문, 기기별 전체 런타임 파일, 모델 가중치, 사용자 검토 입력을 새로 게시하지 않았다. 공개 결과는 표 검증에 쓰고, 이어서 실행할 때는 기존 로컬 기록을 사용한다.
