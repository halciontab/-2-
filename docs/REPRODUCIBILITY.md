# 재현성 검증

## 실험 재현 조건

- 프로젝트 루트에 `requirements.txt`와 `data/raw/SkillCraft1_Dataset.csv`를 둔다. 분석 모듈은 현재 작업 환경의 계정 경로를 사용하지 않는다. `data/README.md`의 SHA256으로 배포 원본을 확인할 수 있다.
- 데이터 분할과 CV 시드는 42다. `.gitattributes`에서 원본 및 생성 CSV의 Git 줄바꿈 변환을 해제했다. `split_manifest.csv` SHA256은 `466f9ffe555cf83cadb61eb4ee5133cac2de0250436adf5d9ed0beec2a40299c`이다.
- CV는 다섯 고정 fold를 반복 사용한다. 모델별 실행 시간과 그림 파일은 환경에 따라 달라질 수 있다. 동결된 선택, 평가 지표와 예측의 재현 여부는 별도로 확인한다.
- Python 및 직접 의존성 버전은 `requirements.txt`와 노트북 실행 첫 부분을 참조한다. 수치형 분석을 위한 의존성만 Colab 설치 목록에 포함했다. 검증용 pytest·nbclient·ipykernel과 PPT 생성용 python-pptx는 별도로 사용했다.

## 전체 실행 명령

```bash
python -m pip install -r requirements.txt
python -m src.prepare_data --phase all
python -m src.experiment eda
python -m src.experiment cv
python -m src.evaluate
python -m pip install pytest==8.4.2
python -m pytest -q
```

## 노트북 전체 실행 재현

`src/`, `tests/`, `notebooks/`, `data/raw/`, `data/README.md`, `requirements.txt`만 있는 별도 프로젝트 루트를 준비한다. 가상환경의 Python에서 실행한다. 이 절차는 모든 split과 평가 결과를 원본 CSV부터 새로 생성한다.

```bash
python -m pip install -r requirements.txt pytest==8.4.2 nbclient==0.10.2 nbformat==5.10.4 ipykernel==6.29.5
python -m pip check
python -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; p=Path('notebooks/StarCraft2_Skill_Prediction.ipynb'); n=nbformat.read(p, 4); NotebookClient(n, kernel_name='python3', timeout=900, resources={'metadata': {'path': str(Path.cwd())}}).execute(); nbformat.write(n, p)"
python -m pytest -q
```

## 클린 Windows 실행 결과

Windows Python 3.11.9의 새 가상환경에서 `pip check`를 통과했다. Intel Core i5-13500HX CPU에서 원본만 포함한 별도 폴더의 노트북 전체 실행은 55.02초 걸렸다. 노트북 안에서 기록한 데이터 준비부터 최종 평가까지는 52.7초이며, 의존성 설치 시간을 제외한다. 최초 실행과 동결 모델, 두 모델의 테스트 Macro F1과 원시 혼동행렬, `submission.csv`의 값과 순서가 일치했다. `pytest -q`는 8개 통과했다. 경고와 재시도 이력은 [작업 로그](WORKLOG.md)에 있다.

## 클린 Linux 실행 결과

같은 CPU의 Ubuntu 26.04.1 LTS WSL2와 CPython 3.13.18에서 원본만 포함한 별도 폴더에 의존성을 새로 설치했다. `pip check` 결과 충돌이 없었다. 모든 코드 셀을 `nbclient`로 실행하는 데 116.02초, 데이터 준비부터 평가까지 112.7초가 걸렸다. `pytest -q`는 8개가 3.59초에 통과했다. 원본과 모든 정제 CSV의 바이트 해시, Windows의 CV fold별 점수, 두 테스트 지표와 혼동행렬, 순열 결과, 제출 668행의 ID·예측·순서가 일치했다. 평가 CSV의 줄바꿈은 OS 기본값을 따른다.

## 실제 Colab 런타임

Google에서 제공하는 Colab 세션의 실제 실행은 미확인이다. 제출 전 해당 세션에서 **런타임 → 세션 다시 시작 및 모두 실행**으로 확인한다. 커널이 실행을 끝내면 `outputs/metrics.json`과 `outputs/submission.csv`가 생성되는지 확인한다. CPU 종류, 패키지 캐시, 설치·연결 시간은 Colab 환경에 따라 달라진다. [Colab FAQ](https://research.google.com/colaboratory/faq.html)
