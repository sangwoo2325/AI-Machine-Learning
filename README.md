# 런지·푸시업·스쿼트 분류 | 최종 보고서 실행 안내

최종 보고서와 데모는 **ActionLab_v3**를 사용한다. 저장소 전체를 내려받아 압축을 푼 후 README가 있는 위치에서 아래 명령을 순서대로 실행한다. 세 ZIP은 각기 다른 폴더를 담고 있으며 같은 위치에 풀어야 한다. 원본 영상은 포함하지 않는다.

~~~powershell
python -m zipfile -e v3_model.zip .
python -m zipfile -e v3_poses.zip .
python -m zipfile -e v3_data.zip .
cd ActionLab_v3
~~~

이후 모든 v3 명령은 이 폴더에서 실행한다. Python 3.11 환경에서 기본 결과를 먼저 검증할 수 있다. 시연 영상 재생성은 아래 별도 Python 3.10 환경을 사용한다. 데이터 출처는 압축 해제 후 sources/README.md에 있다.

# ActionLab v3 · 골격 보정과 가림 증강

15편으로 학습하고 12편에서 테스트한 런지·푸시업·스쿼트 3분류 후속 실험이다. 모든 모델이 30프레임 창과 15프레임 이동 간격을 공유한다. 원본 영상 없이 재학습과 시연이 가능하다. 방법과 한계는 별도 분석 PDF에 정리했다.

## 실험의 출발점

V3 검수본은 눈으로 원본을 확인하고 촬영별 접촉점 및 관절 관계를 적용했다. 가려진 관절을 억지로 그리지 않도록 제외했더니 외부 푸시업 2편에서는 검수본으로 학습한 8특징 MLP가 스쿼트로 잘못 판단했다. 동작을 이미 아는 사람이 평가 자료까지 수정하면 분류기가 가림 패턴을 단서로 쓸 수 있다. 이에 검수본은 학습에 사용하고 평가에는 공통 자동 처리만 적용하는 조합을 함께 비교했다.

추천 예시 모델은 weights/corrected_upper_gap.pth 이다. 15편에서 검수한 좌표를 사용하고 양쪽 팔꿈치 각도를 각각 독립적으로 20% 확률로 30프레임 내내 가린다. 평가 시에는 추출된 tracks에 공통 자동 처리만 적용한다. 팔꿈치만 가리는 실험은 하체까지 가렸을 때 발목 간격과 무릎 각도가 사라지는 영향을 비교하기 위해 추가했다.

|학습 및 평가 조건|교차검증|직접 3편|외부 9편|
|---|---:|---:|---:|
|v2 기존 보정|95.5|92.4|93.2|
|검수 → 검수|86.6|96.5|67.1|
|자동 → 자동|92.7|97.7|84.0|
|검수 → 자동|93.7|100.0|92.1|
|검수 → 자동, 팔꿈치 가림|98.8|99.4|94.1|

단위는 영상별 구간 정답률의 평균(%)이다. 시드 42, 43, 44를 같은 비중으로 평균했다. 추천 예시는 세 시드 모두 12편의 영상 단위 정답을 맞혔다. 시드 42의 구간별 결과는 118/123이다. 기존 결과를 확인한 후 실험 조건을 추가했으므로 탐색적 비교다. 새 촬영자에 대한 독립 시험 성능으로 단정할 수 없다. 테스트 세트가 작고 조건별 차이가 작으며 교차검증은 영상별로 분리했다. 교차검증 점수가 가장 높은 단일 조건과 외부 점수가 높은 조건은 다를 수 있다. 모드별 결과 원문은 summary.csv에서 확인할 수 있다.

## 재현 순서

Python 3.11, NumPy 2.4.6, PyTorch 2.14.1에서 CPU를 사용했다. PowerShell에서 압축을 푼 뒤 ActionLab_v3 폴더에서 실행한다. 제공된 입력과 가중치를 먼저 검증한다.

```powershell
python -m pip install -r requirements.txt
python check.py
python predict.py
```

전체 실험 재실행은 다음과 같다. 저장된 결과를 다시 쓰므로 별도 복사본에서 실행한다. 기본 병렬 작업 수는 최대 5개이고 작업마다 CPU 스레드 2개를 사용한다. run.py --resume은 이미 끝난 학습 조건을 건너뛴다.

```powershell
python run.py
python summary.py
python check.py
python predict.py
```

- run.py는 3종 학습 자료 × 17가지 조건 × 시드 3개 × (5겹 교차검증 + 전체 학습)으로 918회 학습한다. 각 모델은 같은 원본에서 만든 세 가지 평가 입력을 모두 예측한다. 17가지에는 관절의 사용 가능 여부만 입력하는 대조 실험도 포함한다. weights 폴더에는 전체 학습에서 시드 42로 얻은 모델 51개를 저장했다.
- check.py는 시드 42 체크포인트의 1,836개 영상 단위 예측과 정답 구간 수를 검증한다. 가려진 좌표를 임의로 변경해도 모델 입력이 같음을 확인한다. summary.py는 두 v2 기준 모델 결과가 v2_reference.csv와 일치하는지 검사한다. 수치 비교는 실행 환경에 따라 차이가 날 수 있다.
- predict.py는 추천 모델의 12편 분류와 특징 대체 실험을 계산한다. probe42.csv에서 평균 대체와 0 대체를 구분한다. sensitivity.csv는 각 자료로 학습하고 동일 방식으로 평가한 무증강 모델의 0 대체 기록이다.
- summary.csv의 mean은 영상별 구간 정답률의 평균, video는 확률 평균으로 영상 하나의 정답을 정했을 때의 정답률, pooled는 전체 구간 수 기준 정답률이다. sd는 세 시드 간 표준편차다. per_video.csv에는 각 영상의 세 시드 결과가 있다. 0은 런지, 1은 푸시업, 2는 스쿼트다.
- 대표 입력은 몸통 기울기, 양쪽 팔꿈치·무릎·고관절의 각도 코사인, 몸 기준 발목 앞뒤 간격이다. 8개 값 × 30프레임을 240차원 벡터로 펼친다. geometry는 간격을 뺀 7개 값이고 no_*는 이 7개에서 해당 특징을 더 제외한다. 사용 불가한 관절이 하나라도 있으면 관련 특징을 0으로 대체한다. 이 0이 가진 패턴 자체도 예측에 영향을 줄 수 있다.

## 좌표와 시연 영상 재생성

분류에 필요한 baseline, auto, corrected가 모두 포함되어 있다. baseline은 v2의 3차원 좌표다. 외부 런지 g13의 수동 재추적이 포함됐다. corrected는 촬영별 검수본이며 quality3d가 0인 점을 숨긴다. 1은 추정 또는 제약, 2는 관측 기반이다. 검출 누락에 대한 보간값은 품질 1로 사용할 수 있다. auto는 공통 전처리 결과다. tracks의 원래 검출 위치만 사용하며 수동 ROI를 읽지 않는다. 프레임 사이의 공백은 필터 내부에서만 보간하고 창은 연속 검출 시점만 허용한다. 입력별로 같은 프레임 번호인지 검사한다.

다음은 별도 Python 3.10 환경에서 실행한다. automatic.py는 영상별 검수 결과와 라벨을 사용하지 않는다. review_src/world.py는 보관된 tracks와 roi.npz에서 검수본을 재현하며 corrected와 audit.csv를 다시 작성한다. demo.py는 시드 42의 timeline42.csv를 사용한다. 왼쪽에는 검수한 골격을 표시하고 오른쪽에는 자동 입력을 분류한 결과를 표시한다. 구간별 예측에는 해당 프레임에 중심이 가장 가까운 유효 구간을 사용한다. 영상 단위 결과는 모든 구간의 softmax 확률을 평균한 값이다.

```powershell
python -m pip install -r requirements-video.txt
python automatic.py
python review_src/world.py
python demo.py
```

영상 출처 및 사용 조건은 sources/README.md에 있다. 직접 촬영 원본과 외부 영상 원본은 배포 파일에 넣지 않았다. 자료를 공개하거나 과제 시스템에 제출하지 않았다.


---

# 이전 실험 v2 (보고서 7쪽)

아래는 저장소 루트에서 실행하는 별도 실험이다. v3 실행에는 필요하지 않다.

# 발목의 앞뒤 간격은 런지와 스쿼트를 구분하는 데 도움이 될까?

런지·푸시업·스쿼트 3분류 실험. 15편으로 모델을 개발하고 새 개인 영상 3편과 UCF101 9편에서 평가했다. 이 저장소는 27편의 관절 좌표와 라벨을 포함한다. 원본 영상 없이 학습, 재평가, 예측 및 골격 데모를 실행할 수 있다. 영상 출처는 [sources](SOURCES.md)에 있다.

## 먼저 데이터와 모델 압축 풀기

저장소를 내려받아 루트 폴더에서 아래 두 명령을 한 번 실행한다. keypoints.zip에는 poses와 corrected가, results.zip에는 가중치 25개와 결과표, 출처 기록을 담은 results와 sources가 있다. 이 페이지에서 바로 확인할 수 있도록 [떨림 지표](quality.csv)와 [모델별 실험 결과](filtered_summary.csv)도 별도로 제공한다.

```powershell
python -m zipfile -e keypoints.zip .
python -m zipfile -e results.zip .
```

## 골격 보정 후속 실험

27편의 검출 프레임 7,479개를 영상별로 처리했다. 신체 좌우가 짧게 뒤집히면 시간상 이웃과 비교해 재배치한다. 연속 검출 구간에서 좌표별 3프레임 중앙값을 구하고 2~4프레임 사이에 급격히 벗어났다가 돌아오는 좌표를 선형 보간한다. 가시성과 주변 궤적을 반영해 가중 평활을 하고, 팔과 다리 길이가 해당 구간의 중앙값에서 과도하게 벗어나지 않도록 조정한다. 앞뒤 프레임이 모두 필요한 오프라인 처리다. 검출이 끊긴 지점은 연결하지 않는다.

|전처리|15cm 초과 횟수|평균 2차 차분 크기 (mm/프레임²)|교차검증|개인 3편|외부 9편|
|---|---:|---:|---:|---:|---:|
|원 좌표|464|25.33|95.3%|91.8%|94.2%|
|5프레임 평균|59|5.70|95.2%|91.8%|92.3%|
|3프레임 중앙값|289|17.31|95.2%|90.6%|93.8%|
|중앙값과 추가 보정|1|3.31|95.5%|92.4%|92.3%|
|위 보정과 외부 1편 재추출|0|3.28|95.5%|92.4%|93.2%|

연속한 두 프레임에서 주요 17개 지점 중 하나라도 15cm 넘게 움직인 경우를 한 번 센다. 재추출 전 남은 한 건은 v_Lunges_g13_c01의 171~172번으로, 두 프레임만 이어져 30프레임 입력에서 제외된다. 2차 차분은 영상별 평균의 평균이며 실제 동작의 가속도도 반영한다. 두 지표만으로 실제 관절 위치와의 오차를 알 수는 없다.

외부 런지 v_Lunges_g13_c01은 통나무에 머리가 가려 코가 골반 아래로 잡힌 프레임이 185개였다. 이 한 편은 retrack.py로 인물 주변의 정방형 영역을 수동 지정하고 MediaPipe Heavy로 재추출했다. retracked.npz를 포함하므로 재현에 동영상은 필요 없다. 원본이 있는 경우 pose-video 환경에서 `python retrack.py 경로/v_Lunges_g13_c01.avi`를 실행하면 재생성된다. 기존 259개 시점 중 재검출하지 못한 10개는 최대 4프레임 공백 내 선형 보간으로 채우고 가시성은 0으로 기록했다. 그 뒤 원래 나뉜 구간 안에서만 보정했다. 그림에서 보이지 않는 머리·손의 실제 위치는 확정할 수 없다.

마지막 행이 stable 모델과 시연 영상에 적용된 결과다. results/before_roi_*.csv는 이 한 편을 다시 추출하기 전의 기록이다. 두 단계의 학습 자료는 동일하다. 재추출 전 대조 실험은 별도 사본에서 stabilize.py의 USE_RETRACK을 False로 바꾸고 stabilize.py, study.py --filters, metrics.py를 다시 실행하면 된다.

표의 정답률은 관절 특징 7개와 발목 간격을 사용한 MLP의 영상별 구간 정답률을 세 시드로 평균한 값이다. 기존 19개 조건에 전처리 3종 × 모델 2종을 추가했다. 이전 테스트를 확인한 뒤 같은 영상에서 진행한 탐색 실험이다. 최초 실험의 smooth는 30프레임 창 안에서 처리했고 위의 후속 실험은 창을 만들기 전에 연속 구간 전체를 처리했다. 각 조건에서 학습·검증·테스트에 같은 방법을 적용했다.

원본은 poses, 보정본은 corrected 폴더에 있다. results/quality.csv는 영상별 안정성, filtered_summary.csv는 후속 모델들의 정답률, filtered_windows.csv는 시드 42의 구간별 예측을 담는다. predict.py의 기본 모델은 stable_geometry_stance다. 원본을 넣으면 자동 보정하고 corrected 폴더 안의 자료는 중복 보정하지 않는다.

## 재현 절차

Windows PowerShell에서 저장소 루트로 이동한다. 첫 환경은 Python 3.11.18, PyTorch 2.14.1+cu130, NumPy 2.4.6에서 실행했다. 연산은 CPU 2스레드이며 GPU는 필요 없다. CPU용 PyTorch가 이미 설치돼 있으면 해당 환경을 사용할 수 있다. 저장된 모델을 검증하려면 학습 전에 check.py를 실행한다.

```powershell
conda create -n pose-study python=3.11 -y
conda activate pose-study
python -m pip install -r requirements.txt
python check.py
python predict.py poses/t1.npz
python predict.py poses/t3.npz --mode base
```

전체 재학습은 아래 순서로 실행한다. 동일 경로의 결과가 갱신되므로 비교용 원본은 별도로 보관한다. 시드와 CPU 설정을 고정했지만 라이브러리 빌드에 따른 수치 차이가 있을 수 있다.

```powershell
python study.py --cv
python metrics.py --select
python study.py
python metrics.py
python probe.py
python stabilize.py
python study.py --filters --cv
python study.py --filters
python metrics.py
python check.py
```

## 키포인트 추출과 영상 데모

별도 Python 3.10.22 환경에서 실행했다. 첫 동작은 알맞은 MediaPipe Heavy 모델 다운로드를 요구할 수 있다. demo.py는 저장된 시드 42의 구간 예측을 사용한다. 기본값은 좌표를 두 방향에서 렌더링하며, 원래 t1.mp4, t2.mp4, t3.mp4가 있는 폴더를 인자로 주면 개인 영상도 같이 표시한다. 결과는 현재 경로의 ActionDemo_v2.mp4다. compare.py는 같은 프레임에 네 방법을 적용한 PoseComparison.mp4를 만든다. 외부 자료는 골격으로 재생한다. 화면의 프레임에 중심이 가장 가까운 유효 구간을 표시하며 유효 구간 밖은 건너뛴다.

```powershell
conda create -n pose-video python=3.10 -y
conda activate pose-video
python -m pip install -r requirements-pose.txt
python demo.py
python compare.py
```

새 영상은 기존 파일명과 겹치지 않는 이름을 사용한다. 예를 들어 이미 똑바로 서 있는 영상은 python extract.py upright sample.mp4, 옆으로 누운 촬영본은 python extract.py cw sample.mp4로 추출한다. 이후 pose-study 환경의 python predict.py poses/sample.npz로 예측한다.

## 최초 실험의 입력과 평가

- manifest.csv의 fold 1~4는 각 동작의 직접 촬영 번호, 5는 Wikimedia Commons에서 가져온 학습 영상이다. fold 0과 -1은 각각 직접 촬영 및 UCF101 테스트다. 동일 원본의 구간은 한쪽에서만 사용한다.
- poses/*.npz의 data는 프레임 번호, 랜드마크 번호, x, -y, z, visibility 순이다. 33개 지점을 고정 순서로 30프레임씩 묶고 검출 프레임 기준 15칸씩 이동한다. 원본 프레임이 끊긴 후보는 버린다. 라벨 순서는 0 lunge, 1 pushup, 2 squat이다.
- study.py의 features는 몸통 수직 성분의 절댓값과 양쪽 팔꿈치, 무릎, 고관절 내각의 코사인 6개를 만든다. stance는 골반 좌우축에 수직인 수평 방향에 양 발목 차이를 투영한 절댓값이다. geometry_stance는 이 8개 값을 이어 붙여 240차원 MLP 입력을 만든다.
- 5개 검증 분할과 시드 42, 43, 44로 19조건을 비교했다. 각 영상의 구간 정답률을 같은 비중으로 평균하고 3시드 평균이 가장 높은 조건을 선택했다. local_only는 학습 데이터 수를 바꾸는 대조군으로 선정 대상에서 제외했다. 재학습 때는 개발 영상 15편을 사용하며 local_only는 직접 촬영 12편만 쓴다. 시드 42의 가중치를 각 조건별로 저장했다.
- 교차검증에서 선택한 geometry_stance의 영상별 구간 정답률 평균은 개인 91.81%, 외부 94.23%다. base는 개인 100%, 외부 72.35%다. 개인 스쿼트에서 시드 42 모델이 19구간 중 7개를 런지로 오분류했다.
- results/summary.csv의 mean은 영상별 구간 정답률의 평균, sd는 세 시드 사이의 모집단 표준편차다. video는 영상 내 softmax 평균으로 한 번 판정한 정답률, pooled는 전체 구간 정답률이다. 모두 백분율이다. cv.csv, test.csv에는 영상별 집계, windows.csv에는 시드 42의 구간별 확률이 있다. confusion.png와 class_metrics42.csv는 시드 42 기준이다.
- probe.py는 선택한 모델을 고정하고 특징군 하나를 학습 구간의 차원별 중앙값으로 대체한다. sensitivity.csv에서 changed는 원래 판정과 달라지면 1이다. gap과 knee_deg는 대체 전의 구간 평균이다. 이 진단은 입력 변화에 대한 민감도를 측정한다.

![Model accuracy](accuracy.png)
![Confusion matrices](confusion.png)
