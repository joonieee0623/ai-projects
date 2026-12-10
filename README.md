# AI & Development Projects

AI, Computer Vision, Deep Learning, Web Development
분야의 실습 및 프로젝트를 정리한 저장소입니다.

단순한 기술 학습을 넘어 데이터 처리, 모델 구현,
서비스 개발 및 문제 해결 과정을 기록합니다.

## Projects

| Project | Category | Tech Stack |
|---|---|---|
| [Vehicle Counting](./vehicle-counting) | Computer Vision | Python, YOLO, OpenCV, PyTorch |
| [Seoul Apartment Price](./seoul-apt-price) | Deep Learning | Python, TensorFlow, Keras, Pandas |
| [Moa Trip](./moa-trip) | Web Development | Django, MariaDB, JavaScript |

## 1. Vehicle Counting

영상 기반 차량 검출, 추적 및 이벤트 분석 프로젝트

- YOLO11 기반 차량 객체 검출
- ByteTrack 기반 객체 추적
- 차량 통과 수 집계
- ROI 기반 진입, 체류, 이탈 이벤트 분석
- 영상 및 CSV 결과 생성
- Apple M2 CPU 기반 처리 성능 측정

[프로젝트 상세 보기](./vehicle-counting/README.md)

## 2. Seoul Apartment Price

서울시 부동산 실거래가 기반 아파트 가격 예측 프로젝트

- 실거래가 데이터 전처리
- TensorFlow / Keras 회귀 모델 구현
- 자치구 One-Hot Encoding 적용
- 기존 학습 기록 기준 MAE 3.71억 → 2.50억
- 평균 절대 오차 약 32.6% 감소
- 학습 모델 및 전처리 정보 저장 기능 구현

[프로젝트 상세 보기](./seoul-apt-price/README.md)

## 3. Moa Trip

공공데이터 기반 여행 일정 및 관광 정보 공유 플랫폼

- Django 기반 웹 서비스 팀 프로젝트
- MariaDB 데이터베이스 설계 및 모델링
- 공공데이터 API 연동
- 관광지 탐색 및 여행 일정 관리
- 회원, 즐겨찾기, 후기 기능 구현
- DB 구조 개선 및 데이터 처리 문제 해결
- Git / GitHub 기반 팀 협업

[프로젝트 상세 보기](./moa-trip/README.md)

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python, JavaScript, SQL |
| AI / Deep Learning | PyTorch, TensorFlow, Keras |
| Computer Vision | YOLO, OpenCV, ByteTrack |
| Data Analysis | Pandas, NumPy, Scikit-learn, Matplotlib |
| Backend | Django |
| Frontend | HTML, CSS, JavaScript |
| Database | MariaDB |
| Development Tools | Git, GitHub, VS Code, Google Colab |

## About This Repository

각 프로젝트의 구현 과정, 실험 결과,
기술적 한계 및 트러블슈팅을 기록합니다.

실행 방법과 세부 내용은 각 프로젝트의
README를 참고해 주세요.
