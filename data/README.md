# ContractNLI 데이터와 압축문 복원

[프로젝트](../README.md) · [제외 기록](exclusions.json) · [복원 코드](../scripts/restore_contexts.py) · [실험 재현](../docs/reproduction.md) · [결과 목록](../results/README.md)

공식 ContractNLI 파일을 로컬에서 읽고 검수 당시 사용한 Test 119개를 만든다. 공개 저장소에는 제외 결정과 압축 결과 색인을 둔다. 모델을 다시 실행할 필요가 없다.

## 1. 어떤 문서를 사용했나

| 공식 Test ID | 결정 | 검토 근거 |
|---|---|---|
| 52, 97 | 52 유지, 97 제외 | 원문과 정답이 동일했다. |
| 395, 444 | 395 유지, 444 제외 | 표기와 서명 등 일부 차이를 사람이 확인했다. 두 문서의 정답이 같았다. |
| 537, 539 | 둘 다 제외 | 유사한 문서의 정답이 달라 두 문서 모두 제외했다. 라벨을 수정하지 않았다. |

123개에서 **97, 444, 537, 539**를 제외해 119개를 남겼다. 문서당 가설은 17개로, 조건별 평가 문항은 **2,023개**다. [exclusions.json](exclusions.json)에 공식 Test와 전처리 후 파일의 SHA-256을 기록했다. 원문은 정규화하지 않고 보존했다. 정규화는 중복 후보를 찾는 데만 사용했다.

## 2. 원문·Gold Evidence와 추출문 복원

Python 3.11 가상환경을 활성화한 다음 저장소 루트에서 실행한다. 이미 공식 파일이 있으면 다운로드를 생략하고 `--data` 뒤에 세 JSON 파일이 있는 폴더를 지정한다. 기본 탐색 순서는 `data/raw`, `data`다.

```powershell
python run_experiment.py fetch-data --dest data/raw
python scripts/restore_contexts.py --data data/raw
```

기존 프로젝트에서 `data/test.json`이 있다면 아래 명령만 사용한다.

```powershell
python scripts/restore_contexts.py --data data
```

| 복원 파일 | 용도 |
|---|---|
| `private/restored/dataset.json` | 원문 119개, 17개 가설, 정답, 근거 위치, 원문 단위 목록 |
| `private/restored/q0/contexts.jsonl` | Main에서 질문 없이 압축한 결과 |
| `private/restored/q17/contexts.jsonl` | Main에서 질문 17개를 보여준 결과 |
| `private/restored/q8/contexts.jsonl` | Analysis 1에서 질문 8개를 보여준 결과 |
| `private/restored/analysis4/contexts.jsonl` | Analysis 4의 공통 예산 적용 후 최종 결과 |

문서의 `units`는 공식 근거 구간 사이에 빠진 유의미한 텍스트까지 포함한다. 따라서 `selected_ids`는 1부터 시작하는 실험 단위 번호다. Gold Evidence는 각 문서의 `annotations[가설 ID].spans`에 있는 0부터 시작하는 번호로 `spans`를 조회한다. 두 번호 체계를 구분한다.

추출문은 선택 단위를 원문 순서대로 정렬하고 두 줄바꿈 문자로 이어 붙인다. 복원기는 문자 위치와 UTF-8 본문의 SHA-256을 대조한다. Analysis 4의 `kept_by_importance`는 예산을 적용할 때의 우선순위다. 판단 모델에 전달한 순서는 `selected_ids`에서 확인한다.

| 추출형 결과 | 본문 일치 | 그중 빈 선택 | 실패 |
|---|---:|---:|---:|
| Main Q0 | 237 | 0 | 1 |
| Main Q17 | 238 | 6 | 0 |
| Analysis 1 Q8 | 236 | 4 | 2 |
| Analysis 4 | 475 | 2 | 1 |
| **합계** | **1,186** | **12** | **4** |

빈 선택은 `status=ok`, `text=""`이다. 압축 실패는 `status=compression_failed`, `text=null`로 남긴다. 실패 문서의 17문항은 정확도 산출 시 오답으로 포함했다. 미제공 생성형 본문은 `status=ok`, `text_available=false`로 구분한다.

## 3. 생성형 요약 714건

생성형은 단위 번호로 원래 문장을 복원할 수 없다. GitHub에는 문서별 길이·보존율·종료 이유·반복 표시·본문 해시와 판단 결과를 공개한다. [사례 해설](../results/analysis3/report.md#cases)에서 의미 변화의 예를 볼 수 있다.

실험 당시의 `runs/test_memory_safe`, `runs/questions8`, `runs/questions17`이 있는 팀원은 다음 명령으로 본문까지 연결할 수 있다. 모델 출력 714건의 키와 해시를 확인한다.

```powershell
python scripts/restore_contexts.py --runs runs
```

별도로 보관한 요약본을 사용하는 경우 `--runs runs` 대신 `--generated private/generated.jsonl`을 쓴다. 한 행에 `arm`(q0, q8, q17), `document`, `condition`, `text`가 있는 JSONL이다. 개인 기록이 없는 사람은 2단계까지만 진행하면 된다. 새 모델 출력은 공개 결과와 섞지 않는다.

## 4. 출처와 보관 원칙

- Hitachi America, Ltd.가 배포한 [ContractNLI 공식 데이터와 이용 조건](https://stanfordnlp.github.io/contract-nli/) · [Koreeda & Manning, 2021](https://aclanthology.org/2021.findings-emnlp.164/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 원본에서 문서 네 개를 제외하고 실험 단위 ID와 문자 위치를 추가했다. 정답 주석은 변경하지 않았다. 분석 결과는 이 프로젝트에서 산출했다.
- 로컬의 `data/raw/`, `prepared/`, `private/`, `runs/`와 노트북 실행 출력에는 원문이나 요약문이 포함될 수 있다. 공유할 때는 공개 결과표와 색인을 사용한다. 이전 커밋과 이미 내려받은 사본은 이번 구조 변경의 범위에 포함되지 않는다.
