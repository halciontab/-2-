# 스타크래프트 2 플레이어의 행동 패턴 분석 및 숙련도 예측

*Player Skill Prediction from Behavioral Patterns in StarCraft II*

UCI SkillCraft1 리플레이 행동 통계로 관측 리그를 초급(1–3), 중급(4–5), 상급(6–7)으로 분류한다. 프로(8)는 주 분석에서 제외한다.

## Colab에서 실행

노트북은 함수 불러오기, 데이터 불러오기, 데이터 전처리, 결측치·이상치 처리, 모델 학습, 앙상블, 교차검증, 결과 순으로 구성된다. 입력은 [`train.csv`](data/processed/train.csv), [`test.csv`](data/processed/test.csv), [`submission.csv`](data/processed/submission.csv)다.

동결 Random Forest의 예측은 `outputs/submission.csv`, Soft Voting의 예측은 `outputs/submission_voting.csv`에 저장된다. 
확장 CatBoost는 행동 파생변수와 나이·플레이 시간 정보를 사용해 `outputs/submission_improved.csv`를 생성한다.

평가 지표는 MAE다. 학습 5-fold의 MAE는 `outputs/notebook_cv_mae.csv`에 저장된다. 홀드아웃은 예측을 먼저 저장한 뒤 `GameID`로 실제 그룹과 예측을 맞춰 `outputs/holdout_mae.csv`에 기록한다. 평가에는 `test_labels.csv` 또는 저장소의 원본 CSV를 사용한다. 그룹 0·1·2 사이의 평균 절대 오차이므로 값이 작을수록 좋다.

1. [Colab에서 노트북 열기](https://colab.research.google.com/github/halciontab/-2-/blob/main/notebooks/StarCraft2_Skill_Prediction.ipynb)를 선택한다. 파일로 열려면 [실행 노트북](notebooks/StarCraft2_Skill_Prediction.ipynb)을 내려받고 Colab의 **파일 → 노트 업로드**를 사용한다.
2. **런타임 → 런타임 유형 변경**에서 하드웨어 가속기를 **CPU**로 선택한다. Colab의 런타임 구성이 바뀌는 경우 [런타임 버전 안내](https://research.google.com/colaboratory/runtime-version-faq.html)를 참고한다.
3. 새 Colab 세션에서 노트북 위에 코드 셀을 추가하고 아래를 먼저 실행한다. 같은 세션에서 이미 복제했다면 `%cd`와 설치 줄만 실행한다.

   ```python
   !git clone https://github.com/halciontab/-2-.git /content/StarCraft2-Skill-Prediction
   %cd /content/StarCraft2-Skill-Prediction
   %pip install -q -r requirements.txt
   ```

4. 노트북의 8개 셀을 위에서부터 실행하고 `outputs/`에서 제출 파일과 교차검증 결과를 확인한다. Colab이 커널 재시작을 요청하면 재시작 후 프로젝트 폴더로 다시 이동한다.

## 로컬 CPU 실행

프로젝트 루트에서 의존성을 설치한 뒤 노트북을 실행하면 예측 파일이 생성된다. 원본부터 전체 실험을 재현하려면 다음 명령을 실행한다.

```bash
python -m pip install -r requirements.txt
python -m src.prepare_data --phase all
python -m src.experiment eda
python -m src.experiment cv
python -m src.evaluate
```

실행 중 `data/processed/`에 학습·테스트 분할이 생성되고, `outputs/`에 시각화, 평가 지표, 제출 형식 CSV가 생성된다.

## 원본 데이터 출처

Blair, M., Thompson, J., Henrey, A., & Chen, B. (2013). *SkillCraft1 Master Table Dataset* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C5161N](https://doi.org/10.24432/C5161N) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

[원본 CSV](data/raw/SkillCraft1_Dataset.csv)는 UCI ZIP에서 추출한 상태로 보존했다.
[UCI 자료 페이지](https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset)
