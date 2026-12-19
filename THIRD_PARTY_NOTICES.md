# 외부 구성 요소와 출처

## MediaPipe Pose Landmarker Lite

`pose_landmarker_lite.task`는 Google의 공식 배포 주소에서 받은 포즈 추출용 모델입니다. 동작 분류용 가중치는 results 폴더에 있습니다. 파일을 수정하지 않고 포함합니다.

- 제공자: Google / The MediaPipe Authors
- 공식 배포: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
- 공식 문서: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- 공식 저장소: https://github.com/google-ai-edge/mediapipe
- 모델 카드: https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite
- 라이선스: Apache-2.0. MediaPipe 패키지에 포함된 라이선스 전문을 `licenses/MediaPipe_LICENSE.txt`에 보존했습니다.
- 파일 크기: 5,777,746 bytes
- SHA-256: `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`

PyTorch, OpenCV, scikit-learn 등 나머지 외부 패키지는 `requirements.txt`로 설치하며 해당 패키지의 라이선스를 따릅니다.
