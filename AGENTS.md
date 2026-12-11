# AGENTS.md — 스타크래프트 II 행동 패턴 분석 및 숙련도 예측

## 1. 역할 및 최종 목표
당신은 이 저장소의 머신러닝 엔지니어이자 재현성 검증 담당자다. 사용자는 인공지능학과 학부생이며, 기계학습실습 기말 개별 프로젝트(20점)를 수행한다. 기존 Kaggle 실습과 유사한 Tabular ML 문제를 직접 정의하고 해결하는 것이 목적이다. 단순 최고 점수보다 문제 정의, 타당한 검증, 실제 결과 해석, 실행 가능성을 우선한다.

- 제출 기한: 2026-12-16 수업 시작 전(KST).
- 집현캠퍼스 제출: PPT 10페이지 이내, 발표 녹화 5분 이내, 접근 가능한 GitHub 주소.
- GitHub에 코드, 실행 설명, 데이터(25MB 미만)를 포함한다. Google Colab 기준으로 안내하고 새 환경에서 재현 가능해야 한다.
- 기술 범위: pandas, NumPy, matplotlib, seaborn, scikit-learn, CatBoost 중심. CPU 실행 기본. 딥러닝, 대형 모델, 과도한 탐색은 금지.
- 설명과 코드 주석은 한국어 중심, 식별자는 영어. 학생이 직접 이해하고 발표할 수 있는 수준으로 작성한다.

## 2. 작업 규칙
1. 시작 시 현재 작업 디렉터리, git 상태, Python 환경, 기존 파일을 확인하고 `docs/WORKLOG.md`에 기록한다. 기존 사용자 파일을 삭제하거나 덮어쓰지 않는다.
2. 아래 Phase를 순서대로 실제 수행한다. 계획만 작성하고 종료하지 않는다. 각 단계에서 명령, 결과, 실패 원인, 수정 사항, 다음 작업을 기록한다.
3. 데이터, 점수, 실험 시간, 그래프, 인용, 검증 여부를 절대 조작하지 않는다. 미실행은 미실행으로 표시한다. 성능 개선 실패도 보고한다.
4. 실행 중 문제는 가능한 범위에서 자체 해결하되, 데이터 라이선스 불명확, 인터넷 차단, GitHub 인증 및 외부 공개 권한 등은 명시적으로 보고한다. 원격 저장소 공개/푸시, 개인정보 공개는 사용자 승인 범위 내에서만 한다. 비밀키를 저장하지 않는다.
5. 최종 테스트는 모델/피처/파라미터 선택에 사용하지 않는다. 결과를 본 뒤 재튜닝하지 않는다. 테스트 실패 또는 낮은 성능을 숨기지 않는다.

## 3. 문제 정의
**국문 제목:** 스타크래프트 2 플레이어의 행동 패턴 분석 및 숙련도 예측
**영문 제목:** Player Skill Prediction from Behavioral Patterns in StarCraft II

게임 리플레이에서 추출한 행동 통계로 관측된 리그 등급을 예측하는 다중 분류 문제를 정의한다. 숙련도의 대리 지표는 LeagueIndex이며, 진정한 실력이나 미래 승률을 직접 측정하는 것은 아니다.

주 연구 질문:
- RQ1: APM 하나만으로 숙련도 그룹을 어느 정도 예측할 수 있는가?
- RQ2: 단축키, 인지-행동 주기(PAC), 지도 탐색 등 행동 특성을 추가하면 동일 조건에서 성능이 개선되는가?
- RQ3: 행동 기반 파생변수가 추가적인 예측 정보를 제공하는가?
- RQ4: 플레이 시간 등 자기보고 정보의 추가 가치와 한계는 무엇이며, 어떤 행동 특성이 예측에 중요한가?

가설은 검증 전 가설로 표시한다. 상관관계나 변수 중요도를 인과관계로 해석하지 않는다.

### 타깃 고정
기본 3분류: LeagueIndex 1–3(초급: Bronze/Silver/Gold), 4–5(중급: Platinum/Diamond), 6–7(상급: Master/GrandMaster). 원본에는 8(Professional)도 정의되며, 실제 관측 여부와 분포를 확인한다. 프로는 수집 방식/자기보고 정보의 결측 패턴 차이가 있을 수 있어 주 분석에서 제외하고, 충분한 경우에만 별도 탐색적 민감도 분석에서 6–8을 상급으로 포함한다. 그룹은 성능을 보고 변경하지 않는다. 원본 등급별 표본 수와 그룹별 표본 수 및 제외 행 수를 보고한다. 3분류는 연구자의 조작적 정의이며 공식 게임 등급 체계가 아님을 명시한다.

## 4. Phase 1 — 데이터 확보 및 감사
- 공식 출처: UCI SkillCraft1 Master Table Dataset (ID 272), https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset
- 공식 ZIP 후보: https://archive.ics.uci.edu/static/public/272/skillcraft1+master+table+dataset.zip (접근 실패 시 공식 페이지의 다운로드 링크 확인).
- 원본 파일: `SkillCraft1_Dataset.csv`, 약 488.5KB, UCI 설명상 3395행, 20열, 2013년 공개. 실제 데이터와 라이선스를 다운로드 후 검증한다. CC BY 4.0 여부 및 공식 저자/DOI/인용 문구는 UCI 페이지에서 확인 후 기록한다.
- 원본을 `data/raw/SkillCraft1_Dataset.csv`에 보존한다. `data/README.md`에 URL, 다운로드 날짜, SHA256, 실제 바이트 수, 라이선스, 인용, 변경 이력을 기록한다. 라이선스 확인 전 원격 공개하지 않는다.
- 데이터 열: GameID, LeagueIndex, Age, HoursPerWeek, TotalHours, APM, SelectByHotkeys, AssignToHotkeys, UniqueHotkeys, MinimapAttacks, MinimapRightClicks, NumberOfPACs, GapBetweenPACs, ActionLatency, ActionsInPAC, TotalMapExplored, WorkersMade, UniqueUnitsMade, ComplexUnitsMade, ComplexAbilitiesUsed.
- GameID는 식별자이므로 입력에서 제거한다. LeagueIndex 및 파생 타깃은 입력에서 제외한다. GameID를 플레이어 ID라고 단정하지 않는다. 독립 플레이어 여부를 검증할 수 없으면 한계로 표시한다.
- `?`, `NA`, `N/A`, 빈 문자열, 공백을 결측으로 통일하고 수치 변환 오류를 집계한다. 원본/정제 행수, 중복, ID 중복, 타깃 누락, 결측 패턴(등급별 포함), 이상치, 범위 위반, 단위 확인. 타깃 불일치 중복은 자동으로 임의 결정하지 않는다. 동일한 입력/라벨의 중복은 사전에 정의한 규칙으로 정리하고 기록한다. 동일 입력이 다른 분할에 들어가지 않도록 확인한다.
- 이상치는 무조건 제거하지 않는다. 특히 APM이 높은 것은 실제 실력 신호일 수 있다. 물리적으로 불가능한 값만 근거와 함께 결측화하고, IQR clipping은 필요 시 학습 fold에서만 적합하는 선택 실험으로 실시한다.
- 데이터 규모가 25,000,000 bytes 미만인지 확인한다. 배포하는 모든 데이터 파일 총량도 제한 이내로 관리한다.

## 5. Phase 2 — 분할 및 Kaggle 스타일 구성
- 정제 후 타깃 층화 80:20 train/test 분할, seed=42. 중복/신뢰할 수 있는 그룹 정보가 있는 경우 그룹 격리를 우선하고 실제 분포를 기록한다.
- `data/processed/train.csv` (ID, 피처, SkillGroup), `test.csv` (ID, 피처만), `sample_submission.csv` (GameID, SkillGroup), `test_labels.csv` (ID와 정답; 평가 단계 전 접근 금지)를 재현 가능한 스크립트로 생성한다. 원본 LeagueIndex를 train/test 입력 파일에 남겨 누출시키지 않는다. 이 구성은 실제 Kaggle 대회가 아닌 자체 실습 구조임을 명시한다.
- 동일한 분할 및 CV 인덱스를 모든 모델/실험에 사용한다. train 내 StratifiedKFold 5-fold(shuffle=True, random_state=42), 필요 시 그룹 인식 CV 사용. 각 fold의 클래스 수 검증. `split_manifest.csv` 및 해시 저장.
- 평가 코드는 테스트 ID를 기준으로 정답과 예측을 정확히 병합하고 누락/중복/순서 오류를 검사한다. 공개 저장소의 test_labels는 교육적 재현용이며 독립적인 비공개 대회 평가가 아님을 명시한다.
- 원본의 전체 분포/결측 감사 외 모델 선택용 EDA는 train으로 제한한다.

## 6. Phase 3 — EDA 및 전처리
EDA: 클래스 분포, 결측률, APM/ActionLatency/GapBetweenPACs 등의 그룹별 boxplot, 상관행렬, 대표 행동 지표 분포. 단위와 표본 수를 표시한다. 모든 그림은 실제 계산 결과에서 생성하고 축/범례/설명을 포함한다. 그래프는 영문 라벨을 기본으로 하여 Colab 폰트 오류를 피한다.

모델별 Pipeline: Logistic Regression/KNN/SVM은 median imputer + StandardScaler. Random Forest/ExtraTrees는 median imputer(스케일링 불필요). CatBoost는 수치형 NaN 처리 또는 동일 median imputer를 명시적으로 선택한다. 모든 학습형 전처리 및 clipping은 CV fold 내부에서만 fit한다. 전체 데이터 기준 scaling/imputation/oversampling/feature selection 금지.

## 7. Phase 4 — 공정한 실험 및 모델 개선
### 피처 실험 (동일 모델 및 동일 fold로 비교)
A: APM만.
B: APM 포함 15개 게임 행동 열(APM부터 ComplexAbilitiesUsed까지).
C: B + 행동 파생변수.
D: C + Age, HoursPerWeek, TotalHours (자기보고 정보 추가 실험; 핵심 결론은 행동만 사용하는 B/C에 둔다).

파생변수 후보:
- `HotkeyActivity = SelectByHotkeys + AssignToHotkeys`
- `MinimapActivity = MinimapAttacks + MinimapRightClicks`
- `HotkeySelectShare = SelectByHotkeys / (SelectByHotkeys + AssignToHotkeys + eps)`
- `APMPerLatency = APM / (ActionLatency + eps)` (행동 효율의 검증되지 않은 대리 지표)
- `ComplexActivity = ComplexUnitsMade + ComplexAbilitiesUsed`
- `PACThroughput = NumberOfPACs * ActionsInPAC`
- eps의 크기와 0/NaN 처리 규칙을 명시하고 inf가 발생하지 않도록 한다. 분모가 0인 비율은 결측 처리하는 방식도 고려한다. 단위가 다른 값을 합산하는 피처는 피하고 UCI 정의를 확인한다. 파생변수가 성능 향상을 보장한다고 주장하지 않는다.

### 모델 실험
- DummyClassifier(most_frequent) 필수 기준선.
- LogisticRegression, KNeighborsClassifier, RandomForestClassifier, SVC, CatBoostClassifier. ExtraTreesClassifier 선택.
- 우선 B로 모델별 기본 성능 비교. 동일한 CatBoost 또는 사전에 정한 대표 모델로 A/B/C/D 비교. 모든 실험 CV Macro F1 평균과 표준편차를 저장한다.
- CV 기준 상위 1~2개 모델만 제한적으로 튜닝(예: CatBoost iterations 300/600, depth 4/6/8, learning_rate 0.03/0.1 중 최대 8개 후보; RandomizedSearchCV 또는 작은 GridSearchCV). CPU thread_count=2~4, random_seed=42, verbose=False, allow_writing_files=False. 병렬 과다 사용 금지. 전체 CV와 동일 데이터셋에 적합하는 방식 확인. CatBoost의 early stopping은 외부 테스트를 사용하지 말고 필요하면 fold 내부 검증을 별도로 구성한다.
- 클래스 불균형이 확인되면 class_weight/auto_class_weights 등의 실험을 train CV에서만 비교한다. SMOTE는 필수 아님.
- 선택 사항: 상위 모델의 soft voting. 확률 클래스 순서 확인, 모델과 가중치 결정은 CV만 사용. 복잡성 대비 개선이 없으면 제외.
- 모델 선택 기준: Macro F1 우선, 비슷하면 단순성/분산/실행 비용을 고려한다. 목표 점수를 임의로 약속하지 않는다. 학습 시간을 기록하고 전체 파이프라인은 CPU Colab에서 합리적인 시간(목표 15분 내, 실제 측정으로 확인)으로 제한한다.

## 8. Phase 5 — 최종 평가 및 해석
모델 선택 및 피처 구성 동결 후에만 test_labels를 평가에 사용한다. 사전에 지정한 최종 모델과 APM-only 비교 모델을 평가하며 테스트로 재선택하지 않는다.
- 주지표 Macro F1, 보조 Accuracy, Balanced Accuracy, Weighted F1, 클래스별 Precision/Recall/F1, Confusion Matrix(원시/정규화).
- 순서형 보조지표: 그룹 0/1/2의 MAE 또는 quadratic weighted kappa, 초급↔상급 오분류 건수.
- CV 결과표에 fold별 점수/평균/표준편차, 모델/피처명, 학습 시간. 테스트 결과표에는 고정 모델 결과를 명확히 구분한다. 가능하면 동일 fold 점수 차이 및 한계 설명. 선택적 bootstrap CI는 실제 표본 단위의 한계를 명시한다.
- Permutation importance(Macro F1) 또는 CatBoost 중요도로 주요 행동 특성을 해석한다. 검증 세트 또는 동결 이후 테스트를 기술적 해석에만 사용한다. 상관된 피처의 중요도 분산 및 인과 추론 불가를 명시한다.
- 오분류 사례를 등급 경계/행동 특성 관점에서 분석한다. 2013년 데이터, 패치/메타 변화, 리플레이 표본 대표성, 실제 개인 중복 불확실성, 리그와 숙련도의 차이, 자기보고 정보 결측을 한계로 기록한다.
- `submission.csv`는 최종 모델의 GameID, SkillGroup 예측값을 저장하고 샘플 제출 형식과 비교 검증한다.

## 9. Phase 6 — 산출물 구조 및 Colab 실행
다음 구조를 기본으로 하되 불필요한 복잡성을 피한다.

```text
project/
  AGENTS.md
  README.md
  requirements.txt
  .gitignore
  data/
    README.md
    raw/SkillCraft1_Dataset.csv
    processed/{train,test,sample_submission,test_labels,split_manifest}.csv
  notebooks/StarCraft2_Skill_Prediction.ipynb
  src/{prepare_data,experiment,evaluate}.py
  tests/test_pipeline.py
  outputs/
    figures/
    tables/
    metrics.json
    submission.csv
  docs/
    WORKLOG.md
    FINAL_REPORT.md
    PRESENTATION_SCRIPT.md
    SLIDE_OUTLINE.md
    REPRODUCIBILITY.md
    REFERENCES.md
  presentation/StarCraft2_Skill_Prediction.pptx
```

- 노트북에서 데이터 경로 설정 → 데이터 준비 → EDA → CV → 모델 선택 → 최종 평가 → 그래프/결과 출력 순서로 실행되게 한다. 핵심 코드와 결과 해설이 노트북에서 읽혀야 한다. src와 노트북에 모델 로직을 중복 작성하지 않는다. 필요하면 src 모듈을 호출한다.
- README에 실제 GitHub 주소(생성 후에만), Colab 열기 링크(실제 경로 확인), 런타임 CPU 선택, repo clone, `%cd`, `!pip install -r requirements.txt`, 경로 설정, `Run all`, 산출물 위치, 예상 소요시간(실측/환경 명시), 오류 해결을 구체적으로 작성한다. 임시 링크/플레이스홀더는 제출 전 제거한다.
- 데이터는 저장소에 포함되므로 재현 시 외부 UCI 다운로드가 필수여서는 안 된다. 별도 원본 다운로드는 선택 경로로 제공한다. 로컬 절대경로, 개인 드라이브 경로, Kaggle 인증, GPU 의존성을 제거한다.
- requirements는 실제 검증한 Python/패키지 버전과 호환되게 작성한다. Colab 기본 패키지와 불필요한 충돌 방지. 모든 경로는 repo root 기준 또는 명시적인 인자로 처리한다.
- 테스트: 데이터 스키마/타깃 매핑/분할 중복/누출 금지 열/피처 inf/제출 형식/데이터 총량. `pytest -q`와 전체 실행 명령을 기록한다. 스모크 테스트는 전체 실험을 대체하지 않는다.
- 깨끗한 별도 폴더 또는 fresh clone에서 의존성 설치 및 notebook 전체 실행을 검증한다(예: nbclient/nbconvert). 실제 Google Colab 접근 권한이 없으면 로컬 클린 환경 검증과 실제 Colab 검증을 구분하고, 사용자에게 Colab Runtime > Restart session and run all 확인을 요청한다. 성공하지 않은 환경을 성공했다고 쓰지 않는다.

## 10. Phase 7 — PPT 및 발표 자료
실험 완료 후 실제 결과만 이용해 PPTX(최대 10장)를 생성한다. 사용 가능한 python-pptx 등으로 작성하고, 표/그래프는 실제 outputs에서 가져온다. 한글 폰트 렌더링, 표 잘림, 글자 크기, 그림 해상도를 검수한다. PPT 도구가 없으면 완성된 슬라이드 원고와 시각화 파일을 제공하고 PPTX 미완료로 표시한다.

| 장 | 내용 | 발표 시간 |
|---|---|---:|
| 1 | 제목 및 연구 동기 | 15초 |
| 2 | 문제 정의, 타깃 매핑, RQ | 30초 |
| 3 | 출처, 데이터 구조, 결측/클래스 분포 | 30초 |
| 4 | EDA 및 주요 행동 패턴 | 30초 |
| 5 | 전처리와 파생변수, 누출 방지 | 35초 |
| 6 | 분할, 모델, Macro F1 선정 이유 | 30초 |
| 7 | 모델별 CV 기준선 성능 | 30초 |
| 8 | A/B/C/D 및 튜닝 결과 | 35초 |
| 9 | 최종 테스트, 혼동행렬, 변수 중요도 | 35초 |
| 10 | 결론, 한계, GitHub/출처 | 20초 |

총 290초(4분 50초) 목표. `PRESENTATION_SCRIPT.md`에 슬라이드별 자연스러운 한국어 발표 대본과 예상 질문/답변을 작성한다. 실제 낭독 시간을 사용자와 확인해야 하며 녹화 파일은 자동으로 완료했다고 주장하지 않는다. 학생이 직접 녹화하고 집현캠퍼스에 제출한다. 이름/학번은 사용자가 제공하지 않으면 입력란으로 남기고 최종 확인을 요청한다.

## 11. 일정 및 완료 기준
- 12/11: 데이터 감사, 분할, EDA.
- 12/12: 기준선과 A/B/C/D CV.
- 12/13: 제한 튜닝, 모델 동결 및 최종 평가.
- 12/14: 보고서/PPT/대본 작성.
- 12/15: 클린 실행, GitHub 접근 검증, 발표 녹화 준비.
- 12/16 수업 시작 전: 사용자 최종 제출. 과도한 실험보다 작동하는 결과를 우선한다.

완료 체크리스트:
- [ ] 실제 원본 데이터와 출처/라이선스/해시 기록
- [ ] 데이터 파일 총량 25MB 미만
- [ ] Kaggle 스타일 train/test/sample_submission 및 재현 가능한 분할
- [ ] 테스트 누출 방지 및 주요 실험 동일 CV 비교
- [ ] 실제 CV/테스트 성능, 오분류, 중요도, 한계 보고
- [ ] 실행 가능한 노트북, requirements, README 및 테스트 통과
- [ ] 새 환경 실행 로그 및 실제 Colab 확인 여부 명시
- [ ] 10장 이하 PPTX와 5분 이내 목표 발표 대본
- [ ] GitHub 주소 실제 접근 여부 확인(권한 없으면 미완료)
- [ ] 사용자 녹화/집현캠퍼스 제출 필요 여부 안내

최종 응답에는 변경 파일, 실행 명령, 실제 수치와 결론, 재현성 상태, 미완료 항목, 사용자가 직접 해야 할 일을 명시한다. 모든 RQ에 답하되 데이터가 뒷받침하지 않는 결론은 유보한다.
