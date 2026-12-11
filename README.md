# 스타크래프트 2 플레이어의 행동 패턴 분석 및 숙련도 예측

*Player Skill Prediction from Behavioral Patterns in StarCraft II*

스타크래프트 II 리플레이에서 계산한 행동 지표로 해당 표본의 관측 리그 그룹을 예측한다. `LeagueIndex` 1–3은 초급(`0`), 4–5는 중급(`1`), 6–7은 상급(`2`)으로 묶었다. 세 그룹은 연구용 조작적 정의다. 별도의 수집 경로와 자기보고 결측이 확인된 프로(`8`)는 주 분석에서 제외했다. 게임 ID는 파일 결합에만 사용한다.

동일한 5개 학습 fold에서 APM 하나, 전체 행동 지표, 행동 파생변수, 자기보고 정보의 추가 가치를 차례로 비교한다. Macro F1로 모델을 선택한 다음 고정 모델과 APM 기준선을 20% 홀드아웃에서 각각 평가한다. 결과와 오분류 해석은 [최종 보고서](docs/FINAL_REPORT.md)에 정리했다.

## Colab에서 실행

1. [Colab에서 노트북 열기](https://colab.research.google.com/github/halciontab/-2-/blob/main/notebooks/StarCraft2_Skill_Prediction.ipynb)를 선택한다. 파일로 열려면 [실행 노트북](notebooks/StarCraft2_Skill_Prediction.ipynb)을 내려받고 Colab의 **파일 → 노트 업로드**를 사용한다.
2. **런타임 → 런타임 유형 변경**에서 하드웨어 가속기를 **CPU**로 선택한다. Colab의 런타임 구성이 바뀌는 경우 [런타임 버전 안내](https://research.google.com/colaboratory/runtime-version-faq.html)를 참고한다.
3. 첫 실행 셀은 프로젝트 루트를 찾는다. 새 Colab 세션의 별도 코드 셀에서 아래 두 줄을 먼저 실행한다.

   ```python
   !git clone https://github.com/halciontab/-2-.git /content/StarCraft2-Skill-Prediction
   %cd /content/StarCraft2-Skill-Prediction
   ```

   로컬 프로젝트만 있는 경우 PowerShell에서 입력 파일 ZIP을 준비한다. 노트북 첫 셀에 업로드 창이 열리면 이 ZIP을 선택한다.

   ```powershell
   Compress-Archive -Path src,data,requirements.txt -DestinationPath ../skillcraft-colab.zip
   ```

4. 의존성 설치 셀이 자동으로 동작한다. 수동으로 설치하려면 프로젝트 루트의 Colab 코드 셀에서 `!pip install -r requirements.txt`를 실행한다. 노트북에서는 `root`로 루트를 지정하며, 자동 탐색으로 찾지 못한 경로는 첫 셀의 `project_dir`에 입력할 수 있다.
5. **런타임 → 모두 실행**을 선택한다. 데이터 감사, 분할, 학습 EDA, 교차검증, 모델 동결, 최종 평가가 순서대로 실행된다. Colab에서 이미 불러온 패키지에 대한 재시작 알림이 표시되면 **런타임 → 세션 다시 시작 및 모두 실행**으로 재실행한다. 결과는 프로젝트의 `outputs/`에서 내려받을 수 있다.

원본부터 실행한 노트북은 Intel Core i5-13500HX CPU에서 클린 Windows Python 3.11.9 기준 55.02초, 클린 Linux WSL2 Python 3.13.18 기준 116.02초 걸렸다. 의존성 설치 시간은 별도이며 실제 Colab 처리 시간은 미측정이다.

제출용 [GitHub 저장소](https://github.com/halciontab/-2-)의 기본 브랜치는 `main`이다. 새 환경의 실행 기록과 실제 Colab 확인 상태는 [재현성 문서](docs/REPRODUCIBILITY.md)에 있다.

## 로컬 CPU 실행

프로젝트 루트에서 실행한다. 전용 가상환경 사용을 권장한다.

```bash
python -m pip install -r requirements.txt
python -m src.prepare_data --phase audit
python -m src.prepare_data --phase split
python -m src.experiment eda
python -m src.experiment cv
python -m src.evaluate
python -m pip install pytest==8.4.2
python -m pytest -q
```

`No module named src`가 표시되면 `requirements.txt`가 있는 프로젝트 루트에서 실행한다. 원본 파일 오류가 나면 `data/raw/SkillCraft1_Dataset.csv`와 [기록된 SHA256](data/README.md)을 확인한다. GitHub 복제본과 업로드 ZIP에 원본이 포함되므로 기본 실행 중 UCI 재다운로드가 필요 없다.

## 데이터와 산출물

- [데이터 설명](data/README.md)에 원본 출처, 라이선스, 해시, 범위 점검과 분할 규칙을 기록했다. `data/processed/`에는 Kaggle 스타일의 자체 실습용 `train.csv`, `test.csv`, `sample_submission.csv`, `test_labels.csv`, `split_manifest.csv`가 있다. 공개되는 `test_labels.csv`는 재현용이다. 모델 선택 이후 최종 평가에서만 읽는다.
- `outputs/tables/`에는 감사, EDA, fold별 CV, 모델 동결, 테스트 지표와 변수 중요도 표가 있다. `outputs/figures/`에는 실제 계산으로 생성한 그림이 있다. `outputs/metrics.json`과 `outputs/submission.csv`에서 최종 결과를 읽을 수 있다.
- [발표 PPT](presentation/StarCraft2_Skill_Prediction.pptx), [발표 대본](docs/PRESENTATION_SCRIPT.md), [작업 로그](docs/WORKLOG.md), [참고 자료](docs/REFERENCES.md).

원본은 Blair, Thompson, Henrey, Chen의 *SkillCraft1 Master Table Dataset*이며 CC BY 4.0으로 제공된다. [자료 DOI](https://doi.org/10.24432/C5161N) · [라이선스](https://creativecommons.org/licenses/by/4.0/)
