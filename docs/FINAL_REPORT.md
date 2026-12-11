# 스타크래프트 2 플레이어의 행동 패턴 분석 및 숙련도 예측

**Player Skill Prediction from Behavioral Patterns in StarCraft II**

행동 지표 15개로 학습한 RandomForest의 보류 테스트 Macro F1은 **0.6160**이고, APM 하나로 학습한 CatBoost는 **0.5715**였다. 동일한 CatBoost와 동일 fold로 피처만 바꾼 비교에서 원본 행동 지표를 더하자 평균 Macro F1이 **0.0630** 올랐다. 파생변수 여섯 개를 더한 효과는 fold마다 달랐다. 자기보고 세 항목은 평균 **0.0286** 개선을 보였으며, 그 근거는 학습 데이터 내부 검증에 한정된다. [CV 결과](../outputs/tables/cv_results.csv) · [최종 평가](../outputs/metrics.json)

## 1. 연구 질문과 타깃

게임 리플레이에서 추출한 수치형 행동 통계로 관측 리그를 세 그룹 중 하나로 분류했다. 리그 그룹은 이 연구의 조작적 정의이며, 이 결과가 측정하는 것은 주어진 표본에서의 리그 그룹 예측 성능이다.

| 질문 | 분석 계획 |
|---|---|
| RQ1. APM 하나로 어느 정도 예측할 수 있는가? | APM-only CatBoost의 CV와 보류 테스트 성능을 측정한다. |
| RQ2. 원본 행동 지표를 추가하면 개선되는가? | CatBoost 설정과 fold를 유지하고 A와 B를 비교한다. |
| RQ3. 행동 파생변수에 추가 정보가 있는가? | CatBoost 설정과 fold를 유지하고 B와 C를 비교한다. |
| RQ4. 자기보고 정보와 주요 행동 지표의 가치는 무엇인가? | C와 D를 CV에서 비교하고 동결한 행동 모델에 순열 중요도를 계산한다. |

실험 전 가설은 APM에 예측 신호가 있으며 원본 행동 지표가 추가 정보를 줄 수 있다는 것이었다. 파생변수와 자기보고 항목의 효과 방향은 열어 두었다. 순서는 `0` 초급(리그 1–3), `1` 중급(4–5), `2` 상급(6–7)으로 사전에 고정했다. Professional(8)은 모집 경로와 자기보고 결측 패턴이 달라 주 분석에서 제외했다.

## 2. 데이터 확보, 감사와 분할

2013년 UCI SkillCraft1 Master Table Dataset의 CSV 원본을 보존했다. 원본은 3,395행 × 20열, 500,259 bytes다. 라이선스는 CC BY 4.0이며 공식 데이터 인용은 Blair, Thompson, Henrey, Chen이다. 원본 SHA-256은 `9201edfe8fa842a9a5a53ed2952a2d630cb42b2e7dca6ce982e99455f82abc8b`다. 원 논문이 설명한 일반 참가자의 커뮤니티 모집과 공개 대회 리플레이 수집이 서로 다르고, 실제 프로 55행의 자기보고 항목은 모두 결측이었다. 두 수집 경로를 섞는 민감도 실험은 생략했다. [UCI 데이터 설명](https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset) · [데이터 DOI](https://doi.org/10.24432/C5161N) · [원 논문](https://doi.org/10.1371/journal.pone.0075129)

| 원본 리그 | Bronze | Silver | Gold | Platinum | Diamond | Master | GrandMaster | Professional |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 코드 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| 행 수 | 167 | 347 | 553 | 811 | 806 | 621 | 35 | 55 |
| 그룹 | 초급 | 초급 | 초급 | 중급 | 중급 | 상급 | 상급 | 제외 |

정제 과정에서 `?`, `NA`, `N/A`, 빈 값과 공백을 공통 결측으로 변환했다. 관측된 결측 표기는 `?` 168셀이고 수치 변환 오류, 비유한 값, ID 중복, 타깃 누락은 각각 0건이었다. 원본 등급과 입력 전체가 같은 Diamond 두 행 중 게임 ID가 작은 행을 보존했다. 입력이 같고 원본 등급이 다른 사례는 0건이었다. 생애의 가능한 총시간을 초과한 `TotalHours=1,000,000` 한 셀은 결측으로 바꿨다. 최대 APM 389.8314를 포함한 통계적 이상치는 유지했다. 프로 55행과 중복 1행을 빼고 3,339행을 확보했다. 정제 후 결측은 주간 시간 1셀과 누적 시간 3셀이었다. [데이터 설명](../data/README.md) · [원본 감사](../outputs/tables/data_audit.json) · [등급별 결측](../outputs/tables/data_missing_by_league.csv) · [범위와 IQR 플래그](../outputs/tables/data_ranges.csv)

| 분할 | 초급 (0) | 중급 (1) | 상급 (2) | 합계 |
|---|---:|---:|---:|---:|
| 정제 후 전체 | 1,067 | 1,616 | 656 | 3,339 |
| 학습 | 853 | 1,293 | 525 | 2,671 |
| 보류 테스트 | 214 | 323 | 131 | 668 |

시드 42의 80:20 층화 분할과 학습 내 층화 5-fold를 고정했다. 중복 정리 후 같은 행동 벡터를 공유하는 행은 없었다. 같은 행동 벡터가 남는 경우에는 그룹 단위로 분할하도록 구현했다. 각 검증 fold에 초급 170–171, 중급 258–259, 상급 105행이 배정됐고 각 학습 부분에도 모든 클래스가 포함됐다. `GameID`는 게임 식별자로 자료 병합에만 사용했고 `LeagueIndex`와 함께 모델 입력에서 제외했다. 테스트 정답은 최종 및 비교 모델 설정과 입력 해시를 동결한 뒤 평가에서 읽었다. `data/` 총량은 1,309,223 bytes다. 제공 시험 정답은 교육용 재현 자료이므로 점수의 범위는 이 자체 분할에 한정된다. [분할 요약](../outputs/tables/split_summary.json) · [fold별 클래스 수](../outputs/tables/split_fold_counts.csv) · [분할 해시](../data/processed/split_manifest.sha256) · [모델 동결 파일](../outputs/tables/model_selection.json)

## 3. 학습 데이터에서 관찰한 행동 패턴

| 학습 그룹 | 행 수 | APM 중앙값 (행동/분) | ActionLatency 중앙값 (기록 단위) | GapBetweenPACs 중앙값 (기록 단위) |
|---|---:|---:|---:|---:|
| 초급 | 853 | 75.99 | 77.07 | 48.47 |
| 중급 | 1,293 | 113.31 | 58.70 | 35.96 |
| 상급 | 525 | 155.50 | 47.94 | 28.52 |

상위 그룹에서 APM 중앙값이 높고, PAC 시작부터 첫 행동까지의 지연과 PAC 사이의 간격은 짧았다. APM 범위는 초급 22.06–226.66, 중급 38.03–372.64, 상급 65.37–350.41로 크게 겹쳤다. 학습 Spearman 상관은 APM–ActionLatency −0.813, APM–SelectByHotkeys +0.816, NumberOfPACs–ActionLatency −0.857이었다. `TotalHours` 두 셀이 학습 데이터의 유일한 결측이었다. [행동 요약표](../outputs/tables/eda_behavior_by_group.csv) · [상자그림](../outputs/figures/eda_behavior_boxplots.png) · [행동 분포](../outputs/figures/eda_behavior_distributions.png) · [클래스 분포](../outputs/figures/eda_class_distribution.png) · [결측률](../outputs/figures/eda_missing.png) · [상관행렬](../outputs/figures/eda_spearman.png)

UCI 변수표는 PAC 시간 열에 ms를 기재한다. UCI의 리플레이 타임스탬프 설명과 논문 보조자료의 값 규모를 함께 고려하면 집계 과정에서 단위 환산이 있었을 가능성이 있다. 지연과 간격은 원본 기록값을 유지했고 그림에는 `Recorded units`로 표시했다. 단축키·미니맵 이벤트와 PAC 발생 빈도는 타임스탬프당 수치이며, `TotalMapExplored` 등 개수 척도가 모호한 열은 원본 기록값 그대로 표시했다. [UCI 변수표](https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset) · [원 논문 보조자료](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0075129#sec013)

## 4. 피처와 모델 비교 설계

| 피처 세트 | 입력 | 열 수 |
|---|---|---:|
| A | APM | 1 |
| B | APM부터 ComplexAbilitiesUsed까지 원본 행동 지표 | 15 |
| C | B와 행동 파생변수 | 21 |
| D | C와 Age, HoursPerWeek, TotalHours | 24 |

| 파생변수 | 계산 |
|---|---|
| `HotkeyActivity` | 단축키 선택 빈도 + 등록 빈도 |
| `MinimapActivity` | 미니맵 공격 빈도 + 우클릭 빈도 |
| `HotkeySelectShare` | 단축키 선택 빈도 ÷ HotkeyActivity |
| `APMPerLatency` | APM ÷ ActionLatency. 행동 효율의 탐색용 대리 지표 |
| `ComplexActivity` | 복합 유닛 생산 빈도 + 복합 능력 사용 빈도. 타임스탬프당 두 이벤트의 합 |
| `PACThroughput` | PAC 빈도 × 주기당 평균 행동 수. 타임스탬프당 PAC 행동량의 대리 지표 |

모든 파생변수는 행 단위로 계산했다. 비율에는 `eps=0`을 사용하며 분모가 0 이하이거나 결측이면 결과를 결측 처리한다. 합과 곱은 결측을 전파한다. LogisticRegression, KNN, SVC는 중앙값 대체와 표준화를 fold 안에서 적합하고, RandomForest는 중앙값 대체만 적합했다. CatBoost는 수치 결측을 자체 처리했다. Macro F1은 클래스별 F1을 같은 비중으로 평균하므로 학습 클래스 최대/최소 비가 2.46인 상황에서 주지표로 삼았다. [실험 코드](../src/experiment.py)

기준선 모델은 B로 맞췄다. 피처 비교는 `iterations=300`, `depth=4`, `learning_rate=0.1`의 동일 CatBoost로 같은 fold에서 수행했다. 평균 Macro F1이 가장 높은 B/C 모델 계열만 제한적으로 튜닝했다. 최종 후보는 사전에 행동만 사용하는 B/C로 제한하고, 최고 평균에서 0.001 이내인 후보가 여럿이면 피처 수, fold 표준편차, 평균 점수 순으로 선택하도록 했다. D는 자기보고 정보의 탐색적 증분 비교에 사용했다. [동결 설정](../outputs/tables/model_selection.json)

## 5. 학습 내 교차검증 결과

아래 표의 점수는 고정된 다섯 검증 fold의 평균과 표본 표준편차다. 시간은 다섯 `.fit`의 합이다.

| B 기준 모델 | 평균 Macro F1 | 표본 SD | 학습 시간 (초) |
|---|---:|---:|---:|
| Dummy (최빈 클래스) | 0.21746 | 0.00028 | 0.02 |
| LogisticRegression | 0.63171 | 0.02075 | 0.13 |
| KNN | 0.58847 | 0.02281 | 0.05 |
| RandomForest | **0.64639** | 0.02358 | 3.77 |
| SVC | 0.61236 | 0.02376 | 0.57 |
| CatBoost | 0.64008 | 0.02569 | 5.00 |

| CatBoost 피처 | 평균 Macro F1 | 표본 SD | 학습 시간 (초) |
|---|---:|---:|---:|
| A | 0.57707 | 0.01455 | 1.55 |
| B | 0.64008 | 0.02569 | 5.00 |
| C | 0.64034 | 0.03105 | 6.61 |
| D | 0.66895 | 0.01602 | 6.60 |

| 동일 fold의 차이 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | 평균 | 표본 SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| B − A | +0.031539 | +0.066199 | +0.089629 | +0.082767 | +0.044894 | +0.063006 | 0.024636 |
| C − B | −0.009094 | −0.002702 | −0.001212 | −0.008238 | +0.022542 | +0.000259 | 0.012914 |
| D − C | +0.074882 | +0.039195 | +0.005900 | −0.004511 | +0.027589 | +0.028611 | 0.031092 |

B − A는 모든 fold에서 양수였다. C − B의 평균은 매우 작고, 다섯 fold 중 네 곳에서 점수가 낮았다. D − C는 네 fold에서 양수였으나 크기가 달랐고 한 fold에서 음수였다. fold 학습 표본이 서로 겹치므로 차이의 표준편차는 이 분할의 변동을 기술한다. [CV 원표 및 fold별 점수](../outputs/tables/cv_results.csv) · [대응 차이의 원값](../outputs/tables/paired_feature_differences.csv) · [B 모델 비교](../outputs/figures/cv_models_b.png) · [A/B/C/D 비교](../outputs/figures/cv_feature_sets.png)

| RandomForest B 후보 | 평균 Macro F1 | 표본 SD |
|---|---:|---:|
| 기준, 200개 트리 | **0.64639** | 0.02358 |
| `max_depth=8` | 0.63264 | 0.02171 |
| `min_samples_leaf=5` | 0.64314 | 0.02315 |
| `class_weight="balanced"` | 0.63229 | 0.02184 |

기준 RandomForest B가 세 변형보다 높았다. 클래스 가중치는 학습 클래스 최대/최소 비가 사전에 정한 1.5 이상이라 시험했다. 최종 RandomForest B와 비교 CatBoost A를 그 시점에 동결했다. Windows Python 3.11.9 CPU에서 두 스레드로 12개 설정의 60회 학습과 CV 표·그림 출력을 34.96초에 마쳤다. [fold별 시간](../outputs/tables/cv_fold_scores.csv) · [모델 동결 파일](../outputs/tables/model_selection.json)

## 6. 동결 후 보류 테스트 결과

테스트 668행에서 사전에 동결한 두 모델을 평가했다. 두 모델 모두 학습 2,671행으로 재학습했다. 테스트 `GameID`의 중복, 누락, 순서를 검사하고 정답과 예측을 ID로 일대일 병합했다. 0–2의 순서형 MAE는 예측이 관측 그룹에서 평균적으로 몇 그룹 떨어졌는지 나타낸다.

| 모델 | Macro F1 | Accuracy | Balanced Accuracy | Weighted F1 | 순서형 MAE | 초급 → 상급 | 상급 → 초급 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RandomForest B | **0.61605** | 0.62874 | 0.60055 | 0.62657 | 0.37874 | 3 | 2 |
| CatBoost A | 0.57153 | 0.59132 | 0.55798 | 0.58801 | 0.41766 | 1 | 5 |

테스트 Macro F1 차이는 +0.04451이다. 이 비교에는 모델과 피처의 차이가 함께 들어 있다. 피처 추가의 효과는 같은 CatBoost를 쓴 학습 CV에서 판단했다. 최종 모델 점수는 자체 CV 평균 0.64639보다 0.03034 낮았다. 재학습은 RandomForest 0.80초, CatBoost 0.49초였으며, 평가와 순열 중요도를 포함한 Phase 5는 8.85초였다. [테스트 지표](../outputs/tables/test_metrics.csv) · [전체 평가 기록](../outputs/metrics.json) · [검증된 제출 파일](../outputs/submission.csv)

| 모델 | 실제 그룹 | 표본 수 | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| RandomForest B | 초급 | 214 | 0.6465 | 0.5981 | 0.6214 |
| RandomForest B | 중급 | 323 | 0.6075 | 0.6997 | 0.6504 |
| RandomForest B | 상급 | 131 | 0.6735 | 0.5038 | 0.5764 |
| CatBoost A | 초급 | 214 | 0.6256 | 0.5701 | 0.5966 |
| CatBoost A | 중급 | 323 | 0.5745 | 0.6687 | 0.6180 |
| CatBoost A | 상급 | 131 | 0.5876 | 0.4351 | 0.5000 |

| 최종 모델 실제 그룹 | 예측 초급 | 예측 중급 | 예측 상급 |
|---|---:|---:|---:|
| 초급 214 | 128 (59.8%) | 83 (38.8%) | 3 (1.4%) |
| 중급 323 | 68 (21.1%) | 226 (70.0%) | 29 (9.0%) |
| 상급 131 | 2 (1.5%) | 63 (48.1%) | 66 (50.4%) |

혼동행렬은 실제 그룹을 행으로 두고 행별 비율을 표시했다. 최종 모델은 상급 131행 중 63행을 중급으로 예측했다. 248개 오류 중 243개가 인접 그룹 오류였다. [클래스별 지표](../outputs/tables/test_classification_report.csv) · [최종 혼동행렬 원시값](../outputs/figures/confusion_final_raw.png) · [최종 행 정규화](../outputs/figures/confusion_final_normalized.png) · [APM 비교군 원시값](../outputs/figures/confusion_apm_only_raw.png) · [APM 비교군 행 정규화](../outputs/figures/confusion_apm_only_normalized.png)

## 7. 오분류와 변수 중요도

인접 그룹 오류 243건 중 209건(86.0%)은 관측 원본 리그에서 해당 방향의 경계 리그였다. 초급에서 중급으로 잘못 분류된 83건 중 Gold가 66건, 상급에서 중급으로 잘못 분류된 63건은 모두 Master였다. 테스트에서 Gold 122건의 정확도는 43.4%, Master 124건의 정확도는 47.6%다. GrandMaster는 관측된 7건을 모두 맞혔으며, 7행에서 관측한 맞힘 비율을 모집단으로 일반화할 근거는 제한적이다. [원본 등급별 오류](../outputs/tables/test_league_breakdown.csv)

초급인데 중급으로 분류된 83행의 중앙값은 APM 102.01, 지연 61.14였다. 올바르게 초급으로 분류된 128행의 중앙값은 APM 65.93, 지연 86.31이었다. 상급인데 중급으로 분류된 63행의 중앙값은 APM 135.33, 지연 51.23이고, 올바르게 상급으로 분류된 66행에서는 APM 179.67, 지연 40.46이었다. 예를 들어 Gold 리플레이 `GameID=58`은 APM 122.89, 지연 62.08, PAC 간격 22.69로 관측돼 중급으로 예측됐다. 사례는 오류 방향마다 가장 작은 GameID를 사용했다. 이 비교는 그룹별 행동 분포가 겹치는 양상을 보여준다. [그룹별 행동 중앙값](../outputs/tables/test_behavior_by_prediction_pair.csv) · [대표 오류](../outputs/tables/test_error_examples.csv) · [전체 오류](../outputs/tables/test_misclassifications.csv)

| 변수 | 순열 후 평균 Macro F1 감소 | 반복 SD |
|---|---:|---:|
| ActionLatency | 0.04849 | 0.01899 |
| GapBetweenPACs | 0.02505 | 0.01359 |
| MinimapAttacks | 0.01938 | 0.00887 |
| UniqueHotkeys | 0.00944 | 0.00737 |
| NumberOfPACs | 0.00930 | 0.00826 |
| APM | 0.00449 | 0.00726 |

동결한 RandomForest의 테스트 입력에서 한 열씩 섞어 원래 Macro F1과의 차이를 계산했다. 시드 42로 변수마다 10회 반복했으며, 표의 SD는 그 반복의 변동이다. 이 모델에서 첫 행동 지연, PAC 간격, 미니맵 공격 빈도를 섞었을 때 평균 성능 하락이 가장 컸다. APM과 지연 등 높은 상관을 보이는 열은 예측 정보를 공유할 수 있다. 한 열의 순열이 실제 플레이에서 드문 변수 조합을 만들 가능성도 있다. 따라서 중요도는 이 모델과 표본에서의 예측 의존도를 기술하며, 행동 변경의 인과 효과를 추정할 수 없다. [순열 중요도 원표](../outputs/tables/permutation_importance.csv) · [순열 중요도 그림](../outputs/figures/permutation_importance.png)

## 8. 연구 질문별 결론과 한계

- **RQ1.** APM은 예측 신호를 보였다. APM-only CatBoost의 CV Macro F1은 0.5771, 테스트는 0.5715였다. 최빈 클래스 CV 0.2175를 웃돌았지만 상급 테스트 재현율은 0.4351이었다.
- **RQ2.** 같은 CatBoost에서 원본 행동 열을 추가하면 A → B 평균이 0.5771에서 0.6401로 올랐고 다섯 fold 모두 개선됐다. 이 자료와 검증 조건에서 APM 외 행동 지표가 추가 예측 정보를 제공했다.
- **RQ3.** 여섯 파생변수의 평균 추가 효과는 +0.00026이고 다섯 fold 중 한 곳에서만 개선됐다. 이 설계에서는 안정적인 개선의 근거를 얻기 어려웠다.
- **RQ4.** 자기보고 세 항목을 묶은 D는 C보다 CV Macro F1이 평균 0.0286 높았다. 나이와 주간·누적 시간을 한꺼번에 추가했으므로 개별 기여는 분리할 수 없다. 설문 회상 오차와 프로의 구조적 결측을 고려하면 D의 결과는 해당 자료에서의 탐색적 평균 차이다. 최종 행동 모델의 순열 결과에서는 `ActionLatency`, `GapBetweenPACs`, `MinimapAttacks`의 감소가 가장 컸다.

동일 게임 ID와 행동 벡터를 분리했어도 공개 표의 `GameID`로는 같은 플레이어가 여러 번 등장했는지 검증할 수 없다. 이 표본은 2013년 당시 리플레이와 자발적 설문을 바탕으로 하므로 최신 패치·메타, 다른 서버나 참가자 모집 환경에 대한 일반화는 검증되지 않았다. 리그는 관측된 분류의 대리 지표이며 실제 숙련도와 미래 승률을 직접 평가하려면 별도의 자료와 검증 설계가 필요하다. [자료 수집 배경](https://doi.org/10.1371/journal.pone.0075129)

원본이 저장소에 포함되어 있어 데이터 재다운로드 없이 전체 분석을 다시 실행할 수 있다. 이 보고서의 시간과 수치는 Windows CPU 실행에서 측정했다. [실행 안내](../README.md) · [재현성 검증 상태](REPRODUCIBILITY.md) · [작업 로그](WORKLOG.md) · [참고 자료](REFERENCES.md)
