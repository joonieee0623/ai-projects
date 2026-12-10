# Vision AI 차량 검출 데모

공개 MP4에서 자동차, 오토바이, 버스, 트럭을 검출하고, 박스·클래스·신뢰도를 그린 MP4를 만든다. ROI 모드는 ByteTrack ID와 구역을 영상에 표시하고 진입·체류·이탈을 CSV에 기록한다.

## 설치와 실행

저장소 루트에서 실행한다. 기존 가상환경이 있으면 설치 블록을 건너뛸 수 있다.

```bash
cd "vehicle-counting"
python3 -m venv .venv
.venv/bin/python -m pip install opencv-python ultralytics
```

```bash
curl -fL https://www.pexels.com/download/video/33445783/ \
  -o /tmp/semi-traffic-33445783.mp4
mkdir -p outputs
.venv/bin/python detect.py /tmp/semi-traffic-33445783.mp4 --device cpu \
  --output outputs/pexels-33445783-detected.mp4
```

Ultralytics는 작업 폴더에 `yolo11n.pt`가 없으면 첫 실행 때 모델을 다운로드한다. Pexels 다운로드 명령이 실패하면 아래 원본 페이지에서 직접 다운로드하고 해당 경로를 입력으로 전달한다. 생성한 영상은 `outputs/`에 저장된다.

## ROI 이벤트

```bash
.venv/bin/python detect.py /tmp/semi-traffic-33445783.mp4 --device cpu \
  --roi-config roi.json --output outputs/pexels-33445783-roi.mp4
.venv/bin/python -m unittest -v test_roi_events
```

`roi.json`의 `bounds`는 왼쪽 위를 원점으로 삼는 `[x_min, y_min, x_max, y_max]` 좌표다. 각 값은 프레임 너비 또는 높이에 대한 0~1 비율이다. 예제는 Pexels 33445783 영상에서 차량이 지나가는 중앙 구역과 체류 기준 0.5초를 사용한다. 차량 박스의 중심점이 구역 경계에 있으면 내부로 판정한다.

같은 ID가 구역 안에서 처음 관측되면 `enter`, 진입 이후 경과 시간이 `dwell_seconds` 이상인 내부 프레임에서 한 번 `dwell`, 이후 구역 밖에서 관측되면 `exit`을 기록한다. 같은 ID의 재진입은 새 방문이다. 추적이 끊긴 프레임이나 영상 종료 시점에는 이탈을 추정하지 않는다. 같은 ID가 구역 안에 다시 나타나면 이전 방문이 이어진 것으로 보고 영상 경과 시간을 적용한다.

이벤트는 출력 영상과 같은 이름의 `.events.csv`에 저장된다. CSV의 `time_seconds`는 0부터 시작하는 `frame_index`를 원본 재생 FPS로 나눈 값이다. 이 계산은 고정 프레임레이트 영상을 기준으로 한다.

같은 Apple M2 CPU에서 예제 영상 356프레임을 처리한 결과, 진입 21건·체류 6건·이탈 16건이 기록됐다. 출력은 30 FPS였고 추적·이벤트를 포함한 처리 속도는 단일 실행에서 22.00 FPS(16.18초)였다. CSV의 이벤트 순서, 방문당 체류 1회, 체류 기준 0.5초, 프레임 기준 타임스탬프를 확인했다.

## 처리 흐름과 검증 결과

OpenCV로 프레임을 읽고 긴 변이 최대 1280픽셀이 되도록 비율을 유지해 줄인다. YOLO11n으로 차량을 검출하고 박스를 그린 뒤, 입력의 FPS를 사용해 MP4로 저장한다. 출력은 영상 스트림만 담는다.

| 측정 항목 | CPU 실행 결과 |
| --- | --- |
| 장비 | Apple M2, RAM 8GB, macOS 26.6.2 |
| 실행 환경 | Python 3.14.6, OpenCV 5.1.0.95, Ultralytics 8.4.231, PyTorch 2.15.0 |
| 입력 | Pexels 33445783, 3840×2160, 356프레임 |
| 출력 | 1280×720, 356프레임, MP4V |
| 재생 FPS | 입력 30.00 FPS → 출력 30.00 FPS |
| 처리 속도 | **21.04 FPS**, 356프레임에 16.92초 |

처리 속도는 검출 루프 시작부터 영상 파일 닫기까지 잰 단일 실행 값이다. 루프 내 디코딩, 리사이즈, 첫 추론 초기화, 박스 그리기, 인코딩을 포함한다. 루프 전 영상 열기, 첫 프레임 읽기, 모델 객체 로드는 측정 범위 밖이다.

출력 MP4의 356프레임을 모두 다시 디코딩했고, 입력과 출력의 프레임 수 및 재생 FPS 일치를 확인했다. 첫 프레임에서 차량 박스와 클래스·신뢰도 표시를 확인했다. 차량 검출 정확도와 MPS 성능은 이번 실행에서 측정하지 않았다. MPS 확인에는 같은 실행 명령에서 `--device mps`를 사용하고 별도 출력 경로를 지정한다.

## 공개 MP4 영상 후보

아래 세 영상은 [Pexels 라이선스](https://www.pexels.com/license/) 적용 대상이다. 사용과 편집이 허용되고 출처 표시는 의무가 아니다. 원본과 저자를 아래에 기록했다. 무수정본 판매와 다른 스톡·배경화면 플랫폼에서의 재배포는 금지된다. 원본은 다운로드해서 사용하고 생성 영상은 로컬 출력 폴더에 둔다.

| 원본 | 저자 | 용도 |
| --- | --- | --- |
| [Aerial View of Busy Highway Traffic Flow](https://www.pexels.com/video/aerial-view-of-busy-highway-traffic-flow-33445783/) | João Pavese | 내려다보는 도로 구도의 주간 영상. CPU 검출에 사용 |
| [Aerial View of Busy Urban Highway with Moving Cars](https://www.pexels.com/video/aerial-view-of-busy-urban-highway-with-moving-cars-32087450/) | Joem Castillo | 짧은 도심 도로 영상 후보 |
| [Aerial View of Traffic on Lush Green Highway](https://www.pexels.com/video/aerial-view-of-traffic-on-lush-green-highway-36451035/) | Shlok Rana | 녹지 사이 고속도로를 내려다보는 영상 후보 |
