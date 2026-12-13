# 질문을 활용한 계약서 문맥 압축

**계약서를 압축하기 전에 판단할 질문을 알려 주면 필요한 정보를 더 잘 남길 수 있을까?**  
ContractNLI 계약서 119개에서 같은 17개 가설을 평가했다. **일반 생성형은 질문을 미리 받으면 정확도가 61.05%에서 63.67%로 올랐다.** 원문 정확도는 63.72%였다. 다른 세 압축 방식에서는 같은 개선을 확인하지 못했다.

**[최종 종합 보고서](docs/final_report.md)** · [전체 결과 파일](results/README.md) · [재현 명령](docs/reproduction.md) · [압축문 복원](data/README.md) · [남은 검토](docs/next_steps.md)

## 핵심 결과

| 단계 | 무엇을 비교했나 | 관찰한 결과 |
|---|---|---|
| [Main](docs/RESULTS.md) | 같은 압축 방식에서 질문 0개(Q0)와 17개(Q17) | 일반 생성형(Naive)은 61.05% → 63.67%였다. 두 추출형은 남긴 분량과 정확도가 함께 줄었다. |
| [Analysis 1](results/analysis1/report.md) | 한 압축문으로 미리 보여준 8개와 나머지 9개를 판단 | Naive의 Q0 대비 정확도 변화는 제공 문항 +3.36%p, 미제공 문항 −1.03%p였다. |
| [Analysis 2](results/analysis2/report.md) | 정답 근거를 앞에 배치 | 근거가 있는 1,157문항의 직접 판단은 50.73% → 56.70%였다. 정답 주석으로 순서를 정한 진단 실험이다. |
| [Analysis 3](results/analysis3/report.md) | 자연 길이 압축에서 근거 보존과 오판 | 두 추출형 모두 Q17에서 근거가 덜 남았다. 모든 근거가 남아도 틀린 사례가 있었다. |
| **[Analysis 4](results/analysis4/report.md)** | **같은 문서·추출 방식에서 Q0와 Q17에 공통 토큰 예산 적용** | 길이 기준을 충족한 문서에서 근거 보존율은 일반 +6.37%p, 보존 우선 +1.74%p였다. 정확도 변화는 각각 +0.08%p, +1.56%p였다. |

**길이를 어떻게 비교했나?** Main과 Analysis 1은 모델이 선택한 분량을 측정했다. Analysis 4에서는 원문 30%를 상한으로 두고 두 후보 중 짧은 분량까지 예산을 낮췄다. 문장·조항을 통째로 남겨 길이 허용 범위를 충족한 문서는 일반 73개, 보존 우선 94개였다. 전체와 부분집합 모두 정확도 차이의 95% 신뢰구간에 0이 포함됐다.

[정확도·평균 토큰·시간·실패율](docs/final_report.md#resources) · [Q8 배정과 문항 비교](results/analysis1/report.md#exposure) · [Analysis 4 전체와 길이 매칭 비교](results/analysis4/report.md#effects) · [피드백 반영과 남은 과제](docs/final_report.md#feedback)

## 실험 흐름

```mermaid
flowchart TD
    A["ContractNLI Test 123개"] --> B["중복·라벨 검토 후 119개"]
    B --> C["원문 기준선 Original"]
    B --> D["Main Q0·Q17 / Analysis 1 Q8"]
    B --> E["Analysis 4 추출형 Q0·Q17"]
    D --> F["생성형·추출형 × 일반·보존 우선"]
    E --> G["후보 선택 → 공통 예산 적용 → 원문 순서 복원"]
    C --> H["Qwen3-8B가 가설 17개를 하나씩 판단"]
    F --> H
    G --> H
    H --> I["성능·길이·시간·실패 비교"]
    F --> J["Analysis 3 근거 보존과 오류 대조"]
    B --> K["Analysis 2 정답 근거 앞배치 진단"]
```

Qwen2.5-7B-Instruct가 요약을 쓰거나 원문 조항을 선택한다. 질문 수는 **압축기가 미리 보는 가설 수**다. 판단에는 문서·조건별 문맥 하나를 공유한다. Analysis 2의 직접 판단은 가설별 근거를 앞으로 옮겨 따로 평가했다. [데이터와 실험 설계](docs/experimental_design.md)

## 결과를 확인하는 세 가지 방법

1. **결론부터 읽기** — [연구 질문별 결론](docs/final_report.md#conclusions)과 [해석의 한계](docs/final_report.md#limitations)를 함께 본다. [메인 비교표](results/main/q17/question_effects.csv)에서 정확도·신뢰구간·실제 보존율을 확인할 수 있다.
2. **모델 없이 검증하기** — [공개 결과 검증](docs/LOCAL_FOLLOWUP.md#verify)은 저장된 예측에서 점수를 다시 계산한다. [공식 데이터와 제외 ID](data/README.md)를 이용하면 추출문 1,186건과 Gold Evidence를 로컬에서 대조할 수 있다.
3. **실험 재현하기** — 아래의 Python 3.11 명령을 사용한다. 기존에 완료한 실행 기록은 별도로 보관한다.

## 코드와 재현

| 목적 | 시작할 곳 |
|---|---|
| GPU 없이 저장 결과 검증 | [검증 명령](docs/LOCAL_FOLLOWUP.md#verify) · [verify_results.py](verify_results.py) |
| Main과 Q8 재현 | [Python 3.11 환경 및 PowerShell 명령](docs/reproduction.md) · [메인 Q0](run_memory_safe.py) · [Q17](run_question_analysis.py) · [Q8](run_question_subset.py) |
| Analysis 4 재현 | [실행 순서](docs/LOCAL_FOLLOWUP.md#start) · [실행기](run_followup.py) · [예산 설정](followup.toml) · [후보 선택과 길이 계산](followup/protocol.py) · [집계](followup/analysis.py) |
| 문항별 결과 분석 | [제외 ID와 사유](data/exclusions.json) · [복원 코드](scripts/restore_contexts.py) · [문맥과 예측 연결 방법](docs/reproduction.md#team-data) |

**공개 범위**　현재 파일에는 압축 단계의 문서별 선택 ID·길이·상태·해시와 문항별 판단 결과를 담았다. 계약서와 생성형 요약 714건의 본문은 로컬에서 관리한다. [Analysis 3의 사례 해설](results/analysis3/report.md#cases)은 실제 관찰한 오류를 설명한다.

**진행 상태**　Main과 Analysis 1~4의 결과 정리를 마쳤다. [생성형 요약 180건의 사람 검토](docs/next_steps.md)는 미실시다. Q8 추가 배정과 반복 억제 설정 실험은 후속 연구로 남겼다.

[구현 명세](docs/IMPLEMENTATION.md) · [테스트](tests/) · [의사결정](docs/DECISIONS.md) · [변경 이력](CHANGELOG.md)
