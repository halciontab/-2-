# SkillCraft1 데이터 출처와 정제 이력

## 원본

`raw/SkillCraft1_Dataset.csv`는 2026-12-11(KST)에 UCI 공식 ZIP에서 추출해 바이트 그대로 보존했다. ZIP 크기는 500,403 bytes이며, CSV는 헤더를 제외한 **3,395행과 20열**, **500,259 bytes**이다. [UCI 데이터 설명](https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset), [공식 ZIP](https://archive.ics.uci.edu/static/public/272/skillcraft1+master+table+dataset.zip)

| 항목 | 값 |
|---|---|
| UCI 데이터셋 ID | 272 |
| UCI 등록일 | 2013-10-21 |
| 라이선스 | [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) |
| Creative Commons 저작자 표시 | Mark Blair, Joe Thompson, Andrew Henrey, Bill Chen |
| 원본 CSV SHA-256 | `9201edfe8fa842a9a5a53ed2952a2d630cb42b2e7dca6ce982e99455f82abc8b` |

권장 인용은 Blair, M., Thompson, J., Henrey, A., & Chen, B. (2013). *SkillCraft1 Master Table Dataset* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C5161N](https://doi.org/10.24432/C5161N)

원 논문은 온라인 커뮤니티를 통해 일반 참가자의 리플레이와 설문을 수집했으며, 프로 55게임은 GSL 대회 공개 리플레이에서 확보했다고 설명한다. 원 논문에서는 GrandMaster 35건을 분석에서 제외했고, 여기서는 UCI 원본의 GrandMaster를 연구 설계에 따라 상급에 포함한다. 공개 CSV의 `GameID`는 게임 식별자이며, 표에 플레이어 식별자가 없어 이 파일에서 사람 단위 독립성을 직접 검증할 수 없다. [Thompson 등, PLOS ONE, 2013](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0075129)

## 열과 기록 단위

| 열 | 의미와 사용 단위 |
|---|---|
| `GameID`, `LeagueIndex` | 게임 식별자와 관측 리그 코드. 둘 다 모델 입력에서 제외 |
| `Age`, `HoursPerWeek`, `TotalHours` | 나이(년), 주간 플레이(시간/주), 누적 플레이(시간)의 자기보고 값 |
| `APM` | 분당 행동 수 |
| `SelectByHotkeys`, `AssignToHotkeys` | 단축키 선택·등록 빈도(리플레이 타임스탬프당) |
| `MinimapAttacks`, `MinimapRightClicks` | 미니맵 공격·우클릭 빈도(타임스탬프당) |
| `NumberOfPACs`, `ActionsInPAC` | 인지-행동 주기(PAC) 빈도(타임스탬프당), 주기당 평균 행동 수 |
| `GapBetweenPACs`, `ActionLatency` | 주기 사이 평균 간격, 주기 시작부터 첫 행동까지의 평균 지연. CSV 기록값 유지 |
| `UniqueHotkeys`, `TotalMapExplored`, `UniqueUnitsMade` | 고유 단축키, 방문한 24×24 게임 좌표 격자, 생성한 고유 유닛 유형의 기록값 |
| `WorkersMade`, `ComplexUnitsMade`, `ComplexAbilitiesUsed` | 일꾼·복합 유닛 생산 및 복합 능력 사용 빈도(타임스탬프당) |

UCI 변수표는 PAC 시간 열 두 개에 ms를 기재하지만, 같은 페이지는 리플레이가 `Faster`에서 실제 1초당 약 88.5 타임스탬프를 사용한다고 설명한다. 논문 보조자료의 집계에서는 PAC 지연을 ms로 보고하며, 규모상 CSV 값에 타임스탬프 환산을 적용했을 가능성이 있다. UCI의 `UniqueHotkeys`, `TotalMapExplored`, `UniqueUnitsMade` 설명에는 타임스탬프당이라는 표현이 있으나, CSV 값은 모두 정수이며 논문의 보조 그림은 개수로 표시한다. 이 차이가 있는 열은 CSV 기록 척도를 유지하고 물리적 시간이나 분당 비율로 환산하지 않았다. [UCI 변수 설명](https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset), [PLOS ONE 보조자료](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0075129#sec013)

## 정제·분할 이력

2026-12-11(KST)에 원본을 고정하고 `python -m src.prepare_data --phase all`로 감사와 분할을 재생성할 수 있도록 했다.

| LeagueIndex | 원본 리그 | 원본 행 | SkillGroup |
|---:|---|---:|---|
| 1 | Bronze | 167 | 0 초급 |
| 2 | Silver | 347 | 0 초급 |
| 3 | Gold | 553 | 0 초급 |
| 4 | Platinum | 811 | 1 중급 |
| 5 | Diamond | 806 | 1 중급 |
| 6 | Master | 621 | 2 상급 |
| 7 | GrandMaster | 35 | 2 상급 |
| 8 | Professional | 55 | 주 분석 제외 |

- `?`, `NA`, `N/A`, 빈 값은 대소문자와 공백을 정리한 뒤 결측으로 통일했다. 실제 원본에는 `?` 168개가 있으며 숫자 변환 오류, 비유한 값, ID 중복, 타깃 누락은 각각 0건이다. 프로의 나이·주간 시간·누적 시간은 모두 결측이다. Diamond 원본에서는 주간 시간 1건과 누적 시간 2건이 결측이다.
- 시간 및 행동 측정치의 음수, 주 168시간 초과, 나이 기준의 가능한 생애 총시간 초과를 검사했다. `TotalHours=1,000,000` 한 값은 나이에 1년을 더하고 매년을 366일로 가정해도 가능한 생애 총시간을 초과해 결측 처리했다. 해당 행의 다른 값과 라벨은 보존했다. 원본 IQR 경계는 감사 표에만 기록했다. 최대 APM 389.8314를 포함한 통계적 이상치는 유지했다.
- 입력 18개와 원본 등급이 같은 표본은 가장 작은 `GameID`를 보존했다. 동일한 Diamond 표본 2행 중 1행이 제외됐고, 입력이 같고 원본 등급이 다른 사례는 0건이었다. 충돌 등급이 발견되면 임의로 라벨을 변경하지 않고 같은 행동 벡터를 같은 분할과 CV fold에 배정한다.
- 프로 55행과 중복 1행을 제외해 주 분석에 3,339행을 사용했다. 초급 1,067행, 중급 1,616행, 상급 656행이다. 세 그룹은 이 연구의 조작적 정의다. 주 분석의 결측은 `HoursPerWeek` 1건, `TotalHours` 3건이며 행동 값은 모두 관측됐다. 프로 포함 민감도 실험은 섞이는 수집 경로와 적은 프로 표본을 고려해 수행하지 않았다.
- `processed/`는 교육용 자체 Kaggle 스타일 분할이다. `train.csv`에는 학습 라벨 `SkillGroup`이 있고 `test.csv`에는 입력만 있다. `sample_submission.csv`의 0은 예시값이며 `test_labels.csv`는 선택 동결 뒤 평가용으로만 읽는다. 정답이 함께 배포되는 재현 실습이므로 독립 비공개 대회 평가로 해석할 수 없다.
- `split_manifest.csv`의 `CVFold`는 학습 행의 고정 검증 fold 번호(0–4)다. `GroupKey`는 15개 행동 값이 같은 행을 식별하는 해시다. `split_manifest.sha256`에 파일 해시를 별도 기록한다. [분할 요약 및 실제 데이터 총량](../outputs/tables/split_summary.json), [검증 fold별 표본 수](../outputs/tables/split_fold_counts.csv)

원본 파일이 배포본에 있으므로 재현 시 UCI에 접속할 필요가 없다. 원본 파일이 없을 때는 위 공식 ZIP에서 동일한 이름으로 추출한 뒤 SHA-256을 확인할 수 있다. [원본 감사](../outputs/tables/data_audit.json), [등급별 결측 집계](../outputs/tables/data_missing_by_league.csv), [원본 범위 및 이상치 집계](../outputs/tables/data_ranges.csv)
