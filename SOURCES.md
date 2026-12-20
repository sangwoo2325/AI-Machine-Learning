# 영상 출처와 처리 기록

직접 촬영한 15편의 파일명, 원본 파일 SHA-256, 프레임 수와 역할은 ../manifest.csv에 기록했다. lu1~4, sq1~4, push1~4는 학습용이다. t1은 스쿼트, t2는 푸시업, t3는 런지 테스트용이다. 직접 촬영본은 시계 방향으로 90도 돌린 뒤 긴 변을 최대 720 px로 축소했다. 모든 영상에서 단일 인물 MediaPipe Pose world landmarks를 추출하고 y 부호를 뒤집었다. 외부 영상은 원본 방향을 썼다.

## 학습에 추가한 외부 3편

- lunge1 · Taco Fleur, [Kettlebell Lunge and Twist](https://commons.wikimedia.org/wiki/File:Kettlebell_Lunge_and_Twist.webm), 4–18초. 케틀벨과 회전이 포함된 런지. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- squat2 · FitnessScape, [Squat – exercise demonstration video](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm), 1–7초. 바벨 스쿼트. [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
- fleur · Taco Fleur, [Interval Push-ups](https://commons.wikimedia.org/wiki/File:Interval_Push-ups.webm), 3–16초. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

위 세 자료는 구간을 자르고 오디오를 제거한 뒤 좌표로 변환했다. 각 자료의 변환물에는 위 출처별 라이선스를 적용한다. 같은 출연자일 수 있어 개발 세트의 교차검증은 영상 단위로 해석한다.

## 외부 평가 9편

[UCF101](https://www.crcv.ucf.edu/research/data-sets/ucf101/) · K. Soomro, A. R. Zamir, M. Shah, UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild, CRCV-TR-12-01, 2012. YouTube 영상 기반 연구 데이터. Lunges, PushUps, BodyWeightSquats에서 공통으로 g11, g12, g13의 c01을 예측 전에 지정했다. 이전 탐색 실험과 다른 그룹이다. ucf101.json에 공개 아카이브의 리비전과 파일 경로를 기록했다. 원본 사용자 채널 및 동일인 여부는 미확인이다. 연구용 파생 좌표는 원 데이터의 이용 조건을 따른다.

## 예비 실험

pilot_scores.csv와 pilot_split.csv는 최초 비교의 기록이다. 당시 검증용 푸시업 cdc는 미국 CDC, [Muscle Strengthening at Home](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_Home_-_Push-ups.webm) 66.2–69.9초였다. 이 파일은 최종 27편에 포함되지 않는다. 기본 MLP 구조와 좌표 추출 규칙은 수업 제공 파이썬 예제를 따랐다.
