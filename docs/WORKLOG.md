# 작업 로그

## 초기 환경과 작업 범위

- 작업일 2026-12-11 (KST), 작업 경로는 Windows 사용자 홈 아래 `StarCraft2-Skill-Prediction` 프로젝트 루트.
- `Get-Location`, `Get-ChildItem -Force`, `git status --short --branch`, `git remote -v`, `Get-Content -LiteralPath AGENTS.md -Raw -Encoding utf8`, `rg --files --hidden -g ''!.git''` 실행. 초기 Git은 커밋 없는 `master`, 리모트 없음, 작업 파일은 미추적 `AGENTS.md` 한 개. 프로젝트 루트의 명세 전체를 읽었다.
- `python --version`, `python -m pip --version` 결과 Python 3.11.9, pip 25.1.1. `py` 런처 미설치로 이후 `python`과 가상환경 Python을 직접 사용한다. 기존 `AGENTS.md`는 그대로 보존한다.
- 사전 가설. APM에는 예측 신호가 있고, 원본 행동 지표를 추가하면 성능이 개선될 수 있다. 파생변수와 자기보고 정보의 추가 가치 방향은 확정하지 않는다. 리그 그룹은 사전 명세대로 고정한다.

## Phase 1 · 공식 자료 확보 및 감사

- UCI 공식 페이지와 공식 ZIP을 조회하고 원본 CSV를 내려받아 보존한다.

- UCI 자료 페이지에서 2013-10-21 공개, 자료 DOI `10.24432/C5161N`, 공식 인용 저자 Blair, Thompson, Henrey, Chen, 라이선스 CC BY 4.0을 확인했다. [UCI 공식 자료](https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset)
- `urllib.request.urlopen`으로 공식 ZIP을 호출해 HTTP 200과 500,403 bytes를 확인했다. ZIP의 유일한 항목 `SkillCraft1_Dataset.csv`를 바이트 수정 없이 저장했다. 원본은 500,259 bytes이고 헤더 제외 3,395행이다.
- `Get-FileHash -Algorithm SHA256 -LiteralPath data/raw/SkillCraft1_Dataset.csv` 해시 `9201edfe8fa842a9a5a53ed2952a2d630cb42b2e7dca6ce982e99455f82abc8b`. Git 설정 `core.autocrlf=true`이므로 CSV의 바이트를 보존하는 속성을 추가한다.
- UCI 설명에서 `GameID`는 게임 식별자로 정의된다. 지연과 PAC 간격에는 ms, 여러 행동률에는 replay timestamp당 횟수가 기재돼 있다. [UCI 변수 정의](https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset)
- `python -m src.prepare_data --phase audit` 성공. 원본 리그 1–8 행수는 167/347/553/811/806/621/35/55. `?` 168셀과 수치 변환 오류 0셀, 타깃 누락 0행, GameID 중복 0행을 확인했다. 같은 Diamond 레이블과 동일 18개 입력을 가진 두 게임 기록에서 최소 GameID 한 행만 남겼다.
- 프로 55행의 자기보고 3개 열은 모두 결측이었다. 해당 리그와 중복 1행을 제외해 주 분석 3,339행(초급 1,067, 중급 1,616, 상급 656)을 확보했다. 성립 불가능한 누적 1,000,000시간은 결측화했다. APM 22.0596–389.8314를 포함해 IQR 플래그는 감사에만 썼다. 정제 후 자기보고 결측은 주당 1셀과 누적 3셀이고 행동 지표는 완전했다.
- 원논문의 단위 표기와 UCI CSV 값의 스케일 차이를 확인했다. 지연·간격의 원본 수치를 그대로 보존하고 그림에는 `recorded units`를 쓴다. 원본·정제 결측 표와 범위 분포는 `outputs/tables/data_*`에 저장했다. [원논문](https://doi.org/10.1371/journal.pone.0075129)

## Phase 2 · 층화 분할과 고정 fold

- `python -m src.prepare_data --phase split`으로 seed 42 층화 80:20 분할을 생성했다. 같은 행동 벡터와 다른 자기보고 항목이 있으면 같은 분할과 fold에 둔다. 이 CSV에서는 주 분석 행에 다중 행 행동 그룹이 남지 않아 `train_test_split`과 `StratifiedKFold`를 사용했다.
- train 2,671행(853/1,293/525), test 668행(214/323/131). 검증 fold별 초급/중급/상급은 171/259/105, 170/259/105, 170/259/105, 171/258/105, 171/258/105이다. `test_labels.csv`는 쓰기만 했다. 입력 열, ID, 순서, 행동 벡터 격리를 검증했다.
- 첫 실행의 pandas `FutureWarning`은 모든 test `CVFold` 값이 비어 있는 열의 concat에서 발생했다. test fold를 nullable `Int64`로 명시한 후 `python -W error::FutureWarning -m src.prepare_data --phase all`이 약 2.8초에 완료됐다. 분할 SHA256 `466f9ffe555cf83cadb61eb4ee5133cac2de0250436adf5d9ed0beec2a40299c`가 동일했다. `data/` 총량 1,309,223 bytes.

## Phase 3 · 학습 데이터 EDA와 전처리

- 기본 Python에 CatBoost 1.2.8, seaborn 0.13.2를 설치했다. `python -m src.experiment eda` 성공, 프로세스 약 5.40초. 클래스, 결측률, 그룹별 boxplot, 행동 지표 분포, Spearman 상관 그림을 학습 2,671행에서만 생성했다. 실행 콘솔에서 한글 출력이 깨져 이후 `PYTHONIOENCODING=utf-8`을 지정했다.
- 그룹별 APM 중앙값은 75.99/113.31/155.50이고 범위가 겹친다. ActionLatency 중앙값은 기록 단위 77.07/58.70/47.94, GapBetweenPACs는 48.47/35.96/28.52다. 학습에서 결측은 `TotalHours` 2셀만 관측했다.
- 중앙값 대체와 표준화는 fold별 Pipeline에 배치했다. CatBoost는 NaN을 자체 처리한다. 비율은 `eps=0`으로 두고 분모가 0 이하이거나 결측이면 결과를 결측으로 처리한다. clipping과 oversampling은 실시하지 않았다.

## Phase 4 · CV 비교, 제한 튜닝, 동결

- `python -u -m src.experiment cv` 성공. 12개 설정 × 5-fold, CV 전체 34.96초, 시드 42와 CPU 2스레드. B에서 Dummy 0.21746, LogisticRegression 0.63171, KNN 0.58847, RandomForest 0.64639, SVC 0.61236, CatBoost 0.64008. fold별 점수·표본 표준편차·학습 시간은 `cv_results.csv`와 `cv_fold_scores.csv`에 기록했다.
- CatBoost A/B/C/D 평균은 0.57707/0.64008/0.64034/0.66895. 같은 fold의 차이 B−A는 +0.06301(5/5 상승), C−B는 +0.00026(1/5 상승), D−C는 +0.02861(4/5 상승)이다. 파생변수의 개선은 일관되지 않았다.
- Random Forest의 깊이 8(0.63264), 최소 잎 표본 5(0.64314), 균형 가중치(0.63229) 모두 기본 모델보다 낮았다. 최대·최소 클래스 크기 비율 2.46을 근거로 가중치 비교를 실시했다. 순수 행동 B/C 중 기본 RandomForest_B를 고정했고, 자기보고 D는 연구용 비교로 유지했다.
- 최종 RandomForest_B(트리 200, seed 42), 비교 CatBoost_A(300회, depth 4, 학습률 0.1, seed 42)를 `outputs/tables/model_selection.json`에 동결했다. 학습 CSV SHA256 `f8da38647347e6468e5fb42bf071413a8f1a6d68e95e1f4976f6ec27761bd201`, 분할 SHA256과 일치를 확인한 다음 Phase 5 평가를 시작했다.

## Phase 5 · 고정 모델의 홀드아웃 평가

- `python -m src.evaluate --root .` 성공. 데이터 해시 확인과 두 모델 재학습 뒤 `test_labels.csv`를 처음 읽었다. GameID 일치·순서·중복, 클래스 코드와 제출 형식을 검사했다. 평가 8.85초, 재학습 Random Forest 0.80초, CatBoost 0.49초. 테스트 결과로 재튜닝하지 않았다.
- 테스트 668행에서 최종 모델 Macro F1 0.61605, Accuracy 0.62874, Balanced Accuracy 0.60055, Weighted F1 0.62657, 순서형 MAE 0.37874. APM 전용 비교군은 각각 0.57153, 0.59132, 0.55798, 0.58801, 0.41766.
- 오분류 248건 중 인접 그룹 243건, 초급↔상급 5건이다. 최종 정답 행의 원시 혼동행렬은 `[128,83,3]`, `[68,226,29]`, `[2,63,66]`이다. 10회 순열에서 Macro F1 평균 하락 상위는 `ActionLatency` 0.04849, `GapBetweenPACs` 0.02505, `MinimapAttacks` 0.01938. 정규화 혼동행렬, 클래스별 지표, 오분류 사례, 평가 JSON과 `submission.csv`를 생성했다.

## Phase 6 · 노트북과 클린 환경 검증

- 새 Windows 가상환경에 `python -m pip install -r requirements.txt pytest==8.4.2 nbclient==0.10.2 nbformat==5.10.4 ipykernel==6.29.5`로 의존성을 설치했다. `python -m pip check` 결과 충돌 없음.
- Ubuntu WSL 기본 Python은 3.14.4이며 pip가 없었다. WSL에서 `astral.sh` DNS 해석에 실패해 시스템 네트워크 설정 변경 없이 Windows 기반 검증을 먼저 진행했다.
- 초기 Windows 검증은 새 폴더에 `src/`, `tests/`, `notebooks/`, `data/raw/`, `data/README.md`, `requirements.txt`만 복사한 뒤 `nbclient.NotebookClient.execute()`로 모든 셀을 실행했다. Windows Python 3.11.9 및 Intel Core i5-13500HX에서 총 55.02초, 설치를 제외한 노트북 분석 셀 52.7초였다. 모델 선택, 두 테스트 점수, 혼동행렬, 제출 예측, 분할 데이터를 첫 실행과 비교해 동일함을 확인했다.
- 같은 폴더에서 `python -m pytest -q`는 8개 통과(8.47초)했다. Windows ZMQ 비동기 이벤트 루프 및 matplotlib 내부 pyparsing의 deprecated API 알림은 실행을 멈추지 않았다. 실제 Colab 런타임은 아직 실행하지 않았다.
- Linux 추가 검증은 공식 Astral CPython 3.13.18 배포물의 SHA256을 확인하고 Windows 네트워크로 Linux용 wheel을 내려받아 WSL에서 `pip install --no-index --find-links`로 설치했다. WSL 재시작 때 `/tmp`의 도구가 사라져 환경과 입력을 ext4의 `/var/tmp`에 준비하고 설치와 검증을 한 번의 WSL 실행으로 진행했다. Ubuntu 26.04.1 LTS, WSL2 x86_64, `pip check` 충돌 없음.
- 같은 원본-only 조건에서 Linux `NotebookClient.execute()`는 6개 코드 셀을 116.02초에 마쳤고 분석 셀 기준 112.7초, CV 62.08초, 평가 33.05초였다. `python -m pytest -q`는 8개 통과(3.59초). 원본·정제 CSV 해시, fold별 CV 점수, 평가·순열 값, 제출 ID와 예측 668행이 Windows와 일치했다. OS 줄바꿈에 따른 평가 CSV의 바이트 차이만 확인했다. Linux 결과와 실제 Colab 런타임 확인은 구분했다.

## Phase 7 · 발표 자료 작성과 검수

- Phase 6 Windows 클린 실행 후 실제 `outputs/`의 점수, 표, 그래프로 `python-pptx` 1.0.2를 사용해 16:9 PPTX 10장을 만들었다. 첫 이미지 삽입 시 `WindowsPath` 객체의 `seek` 오류가 나서 경로를 문자열로 변경한 뒤 재생성했다.
- 맑은 고딕을 적용했고 PowerPoint COM으로 10장을 1600×900 PNG에 렌더링했다. 슬라이드 순서와 총 290초 목표 대본, 슬라이드 노트와 질의응답, 이름·학번 입력란을 확인했다. 실제 발표 속도와 녹화는 발표자가 확인한다.
- 첫 렌더에서 어두운 배경의 링크 색이 흐려 고대비 밑줄과 클릭 영역을 적용했다. 최종 10장을 다시 렌더링해 한글, 그래프 축과 범례, 텍스트 경계, 잘림을 확인했다. 산출물의 원본 PNG 4개가 변형 없이 들어 있고 슬라이드 노트 10개와 링크가 열리는 구조임을 검증했다.

## GitHub 게시와 제출 확인

- 사용자가 제공한 `halciontab/-2-`의 공개 접근과 `main` 쓰기 권한을 조회했다. 처음 조회했을 때 저장소는 비어 있었다. 사용자 승인을 받은 뒤에 게시를 시작했다.
- Windows Git의 공백 검사는 배포 CSV의 CRLF를 후행 공백으로 해석했다. `git -c core.whitespace=cr-at-eol diff --cached --check`로 실제 공백을 검사하고 CSV의 원본 바이트를 보존했다.
- 로컬 `git push -u origin main`은 등록된 Git CLI 자격 증명이 없어 인증 단계에서 종료됐다. 연결된 GitHub 쓰기 권한으로 같은 파일을 게시한다.
- GitHub의 `main`에 62개 파일을 게시했다. 로컬과 원격 Git 트리 해시가 일치했다. 공개 GitHub 화면의 제출 파일 목록을 확인했고, 자격 증명 없이 새 폴더에 `git -c credential.helper= clone --depth 1`로 복제한 뒤 원본, 분할 manifest, 노트북, PPTX와 결과 JSON을 대조했다. 복제본의 `python -m pytest -q`도 8개 통과(3.53초)했다.
- GitHub 원격 노트북과 커밋의 바이트가 일치했다. Colab 열기 링크는 HTTP 200과 노트북 이름이 들어 있는 Colab 화면 응답을 확인했다. 실제 Google Colab CPU 세션에서의 분석 실행은 발표자 확인이 남았다. [공개 제출 저장소](https://github.com/halciontab/-2-) · [Colab 열기](https://colab.research.google.com/github/halciontab/-2-/blob/main/notebooks/StarCraft2_Skill_Prediction.ipynb)
