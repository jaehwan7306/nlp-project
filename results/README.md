# 공개 실험 결과

[프로젝트 개요](../README.md) · [최종 종합 보고서](../docs/RESEARCH_QUESTION_RESULTS.md) · [최종 결론](../docs/RESEARCH_QUESTION_RESULTS.md#conclusions) · [연구의 한계](../docs/RESEARCH_QUESTION_RESULTS.md#limitations) · [재현 명령](../docs/REPRODUCIBILITY.md)

메인 실험 **Q0 대 Q17**, **Analysis 1의 Q8**, **Analysis 2의 근거 앞배치**, **Analysis 3의 근거 보존·오류 분석**, **Analysis 4의 추출형 공통 예산 비교** 결과다. 압축 조건은 ContractNLI Test **119문서·2,023문항**을 공유한다. Analysis 2의 압축 없는 직접 판단은 근거 주석이 있는 1,157문항을 비교한다. Q0, Q17, Q8은 압축기에 미리 보여준 가설 수를 뜻한다.

[Main](#main) · [Analysis 1](#analysis-1) · [Analysis 2](#analysis-2) · [Analysis 3](#analysis-3) · **[Analysis 4](#analysis-4)** · [모델 없이 표 검증](../docs/LOCAL_FOLLOWUP.md#verify)

원문과 Gold Evidence는 [공통 `dataset.json`](dataset.json)에 있다. 자연 길이의 압축문은 실행별 `contexts.jsonl`의 `text`에 있다. Analysis 4에는 원문 단위 번호·위치와 문맥 해시를 제공한다. [팀 분석에서 파일을 연결하는 방법](../docs/REPRODUCIBILITY.md#team-data)

<a id="main"></a>

## 메인 실험 · 질문 유무 비교

원문을 그대로 판단한 Original을 기준선으로 두고, 같은 네 압축 방법에서 Q17과 Q0의 차이를 계산했다.

| 실행 | 보고서와 집계 | 문맥과 문항별 기록 |
|---|---|---|
| Original·Q0 | [원문 기준선](main/baseline/report.md) · [Q0 결과](main/report.md) · [성능](main/metrics.csv) · [Original 대비](main/comparisons.csv) | [문맥 JSONL](main/contexts.jsonl) · [판단 JSONL](main/predictions.jsonl) · [예측 CSV](main/predictions.csv) · [기술 진단](main/diagnostics/technical_summary.json) |
| Q17 | [Q17 결과](questions17/report.md) · [메인 비교 Q17−Q0](questions17/question_effects.csv) · [성능](questions17/metrics.csv) | [문맥 JSONL](questions17/contexts.jsonl) · [판단 JSONL](questions17/predictions.jsonl) · [예측 CSV](questions17/predictions.csv) · [기술 진단](questions17/diagnostics/technical_summary.json) |

`question_effects.csv`는 **Q17−Q0**, `comparisons.csv`는 **Original−압축 조건**을 보고한다. CSV의 0.30은 30%를 뜻한다. 실패 문항은 정확도와 Macro-F1의 분모에 포함한다.

[Main·Q8 성능, 평균 길이, 시간과 실패율](analysis/natural_metrics.csv) · [생성형 자동 점검](analysis/generation_checks.csv) · [점검 기준](../docs/RESULTS.md#quality)

### Q0과 Q17 비교 그림

![Q0와 Q17의 정확도, 토큰 보존율, 차이의 신뢰구간](analysis/comparison.png)

회색은 Q0, 파랑은 Q17이다. 정확도 그래프의 점선은 Original **63.72%**다. 성능은 각 방법이 자연스럽게 만든 문맥 길이에서 측정했다.

- [질문 제공 효과 상세 분석](analysis/QUESTION_EFFECTS.md)
- [그림 PNG](analysis/comparison.png) · [그림 PDF](analysis/comparison.pdf)
- [문서별 변화](analysis/document_effects.json) · [가설별 변화](analysis/hypothesis_effects.json)
- [출력 형식 점검](analysis/format_audit_summary.json)

### 길이·판단·실행 기록

| 항목 | Original·Q0 | Q17 |
|---|---|---|
| 문서별 길이·보존율 | [길이](main/lengths.csv) | [길이](questions17/lengths.csv) |
| 혼동행렬 | [혼동행렬](main/confusion_matrices.csv) | [혼동행렬](questions17/confusion_matrices.csv) |
| 시간 | [실행 시간](main/times.csv) | [질문 제공 실행 시간](questions17/question_times.csv) |
| 집계 설정·정의 | [Q0 분석 설정](main/analysis.json) | [Q17 분석 설정](questions17/question_analysis.json) |
| 라벨별 성능 | [클래스 Recall](main/metrics.csv) | [라벨별 변화](questions17/question_label_effects.csv) |

Q0와 Q17의 공개 예측은 각각 10,115건이다. Q17의 예측표에는 앞서 실행한 Original의 2,023건이 함께 들어 있다.

<a id="analysis-1"></a>

## Analysis 1 · 질문 8개 제공

Q8을 메인 실험의 Q0·Q17과 같은 문항에서 비교한다. 새 판단 기록은 네 압축 방법에서 8,092건이다. [Q8 전체 및 제공 여부별 집계](questions8/report.md)

- [실제 압축문](questions8/contexts.jsonl) · [판단 JSONL](questions8/predictions.jsonl) · [세 조건의 문항별 비교 CSV](questions8/paired_predictions.csv)
- [방법별 성능·신뢰구간](questions8/subset_effects.csv) · [가설별 변화](questions8/subset_hypothesis_effects.csv) · [보존율·시간·실패](questions8/subset_resources.csv)
- [제공·미제공 문항의 변화량 차이](questions8/difference_of_changes.csv) · [시드와 해석](questions8/report.md#exposure)
- [문서별 가설 배정](questions8/assignment.json) · [집계 설정](questions8/subset_analysis.json) · [기술 진단](questions8/diagnostics/technical_summary.json)

<a id="analysis-2"></a>

## Analysis 2 · 정답 근거 앞배치

**[근거 앞배치 보고서](position/report.md)**는 판단 모델의 원문 입력과 압축 모델의 입력에서 Gold 근거를 앞으로 옮긴 결과를 설명한다. 원문 직접 판단은 **50.73% → 56.70%**, 압축 실험의 추출형은 자연 순서 대비 **+4.65~+7.76%p**였다. 압축 결과의 비교에는 RTX 5070·4070의 실행 환경 차이와 자연 출력 길이가 포함돼 있다.

| 파일 | 내용 |
|---|---|
| [가설별 직접 판단 길이·시간](position/direct_resources.csv) · [앞배치 압축 통합 지표](position/front_metrics.csv) | 평균 문맥 토큰·처리 시간·실패와 정확도 |
| [직접 판단 성능](position/direct_metrics.csv) · [원본 집계](position/direct_report.json) | 동일 1,157문항의 원문·가설별 근거 앞배치 |
| [앞배치 압축 성능](position/union_metrics.csv) · [앞배치 Q8−Q0](position/union_question_effects.csv) | 근거 합집합 앞배치에서 네 방법·Q0/Q8의 성능과 질문 효과 |
| [앞배치−자연 순서](position/order_effects.csv) | 같은 문항의 정확도 변화·문서 단위 CI·GPU |
| [문서별 정답 수](position/paired_document_counts.csv) | 짝비교 정확도와 CI 재계산 자료 |
| [길이·실패·시간](position/union_resources.csv) · [검증·출처](position/summary.json) | 실제 보존율, 상한·실패, ZIP·입력 해시와 runtime |

Q8은 압축기에 8개를 제공하고 판단에서는 17개 모두를 평가했다. 자연 순서 Q8 배정과 앞배치 배정이 119문서 모두 일치해, 기존 예측을 연결해 비교했다. [가설 배정과 해석 범위](position/report.md#questions)

<a id="analysis-3"></a>

## Analysis 3 · Gold Evidence 보존과 오류

**[근거 보존·오류 분석 보고서](evidence/report.md)**에서 메인 Q0·Q17의 동일 문항 비교, 근거 수준별 오답률, Q8 제공 여부별 변화와 생성형 사례를 확인할 수 있다. 팀원의 분석 노트북과 저장된 출력을 함께 보관했다.

| 파일 | 내용 |
|---|---|
| [analysis3.ipynb](evidence/analysis3.ipynb) | 팀원이 전달한 원본 노트북, 실행 코드·저장 출력·그림·사례 |
| [paired_preservation.csv](evidence/paired_preservation.csv) | Q0·Q17 동일 문항과 Q0·Q8 제공 여부별 평균 GEPR 변화 |
| [preservation_errors.csv](evidence/preservation_errors.csv) | Full·Partial·None의 문항 수, 오답 수와 오답률 |
| [original_correct_flips.csv](evidence/original_correct_flips.csv) | Original이 맞힌 문항의 압축 후 오답 전환율 |
| [summary.json](evidence/summary.json) | 입력·노트북 해시, 집계 범위·제외, Q8 분모, Naive 전환, 상한 도달 기록 |

CSV의 비율 열은 `0.30 = 30%`, `_pp` 열은 퍼센트포인트다. 근거 통계는 Gold 구절이 있고 상태가 정상인 문항을 사용해 전체 정확도와 분모가 다르다. Q0·Q17의 평균 GEPR은 추출형·일반 **87.64% → 64.57%**, 보존 우선 **88.48% → 64.80%**였다. 출력 분량도 함께 줄었다. [측정 방법과 해석 범위](evidence/report.md#scope)

<a id="analysis-4"></a>

## Analysis 4 · 추출형 공통 토큰 예산

**[결과 보고서](analysis4/report.md)** · [실행 명령](../docs/LOCAL_FOLLOWUP.md) · [실험 코드](../followup/) · [예산 설정](../followup.toml)

같은 문서·추출 방식에서 Q0와 Q17의 짧은 후보 길이와 원문 30% 상한 중 최솟값을 예산으로 쓴다. 전체 119문서의 정확도 차이는 일반 +1.09%p, 보존 우선 +1.58%p였다. 길이 기준을 통과한 73개와 94개 문서에서는 +0.08%p, +1.56%p였다.

| 파일 | 담긴 정보 |
|---|---|
| [성능과 비용](analysis4/metrics.csv) · [Q17−Q0](analysis4/question_effects.csv) | 새 Original과 4조건, 전체·매칭 비교, 95% CI, 동일 문항 GEPR |
| [문서별 길이](analysis4/lengths.csv) · [예산·매칭 여부](analysis4/length_pairs.csv) | 압축 476건과 문서·방법별 238쌍 |
| [근거 수준별 오답](analysis4/evidence_errors.csv) · [문항별 결과](analysis4/predictions.csv) | Gold·예측·오류·GEPR과 매칭, 전체 10,115행 |
| [문맥 색인](analysis4/context_index.jsonl) | 압축 결과 476건, 원문 포함 595개 문맥의 단위 번호·범위·SHA-256 |
| [판단 로그](analysis4/predictions.jsonl) · [Test 설정](analysis4/manifest.json) | 판단 원시 출력·실패, 모델 리비전·프롬프트·소스 해시 |
| [Dev 진단](analysis4/dev/diagnostics.json) · [Dev 길이](analysis4/dev/lengths.csv) · [Dev 매칭](analysis4/dev/length_pairs.csv) | 전체 61문서의 기술 점검. 정확도는 계산하지 않았다. |
| [Test 진단](analysis4/diagnostics.json) · [분석 설정](analysis4/analysis.json) | 실패율·길이 기준과 실제 달성률, 신뢰구간 설정 |

`diagnostics.json`의 `accuracy_computed: false`는 기술 진단의 계산 범위를 표시한다. `numeric_checks_passed: false`는 방법별 90% 매칭 목표 미달을 뜻한다. 성능 분석 결과는 `metrics.csv`와 `question_effects.csv`에 있다.

## 출처와 후속 분석

각 파일의 로컬 실행 경로, 원본과 공개본의 SHA256, 공개용 편집 내역은 manifest에 기록했다. JSONL은 저장소 전체를 내려받아 실행 폴더별로 읽을 수 있다. [결과 manifest](manifest.json) · [팀 분석에 필요한 파일](../docs/REPRODUCIBILITY.md#team-data)

계약서 원문과 근거 주석의 출처는 Hitachi America, Ltd.의 **ContractNLI**다. 공개 스냅샷은 Koreeda와 Manning의 공식 Test에서 중복·라벨 불일치 문서 네 개를 제외하고 실험용 원문 단위를 추가한 버전이다. 원문과 근거의 문자 위치를 유지했다. 문맥 파일에는 이 원문과 실험 모델이 생성하거나 선택한 압축문이 들어 있다. [ContractNLI 논문](https://aclanthology.org/2021.findings-emnlp.164/) · [공식 데이터 출처](https://stanfordnlp.github.io/contract-nli/) · [데이터 라이선스 CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

[Analysis 4](analysis4/report.md)는 원문 판단을 포함해 독립 실행했다. 이전 실험과 Test 입력은 같으며, Analysis 4에는 계약서·압축문 본문이나 원시 후보 응답을 싣지 않았다. [공개 자료의 검증 범위](../docs/LOCAL_FOLLOWUP.md#verify)
