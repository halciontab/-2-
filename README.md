# 스타크래프트 2 플레이어의 행동 패턴 분석 및 숙련도 예측

*Player Skill Prediction from Behavioral Patterns in StarCraft II*

UCI SkillCraft1 리플레이 행동 통계로 관측 리그를 초급(1–3), 중급(4–5), 상급(6–7)으로 분류한다. 프로(8)는 주 분석에서 제외한다.

## Colab에서 실행

노트북은 12개 단계의 Kaggle 실습 형식이다. 고정 fold에서 ExtraTrees, Grid Search, Soft Voting을 비교한다. 확장 CV 결과는 `outputs/tables/kaggle_cv_results.csv`에 저장한다. 기존 공개 홀드아웃과 `outputs/submission.csv`는 동결된 Random Forest를 재현한다.

1. [Colab에서 노트북 열기](https://colab.research.google.com/github/halciontab/-2-/blob/main/notebooks/StarCraft2_Skill_Prediction.ipynb)를 선택하고 CPU 런타임에 연결한다.
2. 첫 실행 전에 노트북 상단에 코드 셀을 추가하고 아래 두 줄을 실행한다. 프로젝트를 이미 복제한 세션에서는 `%cd`만 실행한다.

   ```python
   !git clone https://github.com/halciontab/-2-.git /content/StarCraft2-Skill-Prediction
   %cd /content/StarCraft2-Skill-Prediction
   ```

3. **런타임 → 모두 실행**을 선택한다. 노트북에서 의존성을 설치하고 분석을 실행한다. Colab에서 재시작을 요청하면 **세션 다시 시작 및 모두 실행**을 선택한다.

[노트북 파일](notebooks/StarCraft2_Skill_Prediction.ipynb)을 직접 업로드해도 된다. GitHub 복제 없이 실행할 경우 `src/`, `data/`, `requirements.txt`를 담은 ZIP을 준비해 노트북 첫 셀에 업로드한다.

## 로컬 CPU 실행

복제한 프로젝트 루트에서 다음 명령을 차례로 실행한다.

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
