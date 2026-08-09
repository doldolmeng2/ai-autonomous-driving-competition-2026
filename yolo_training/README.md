# Traffic-light YOLOv8 training

Roboflow에서 라벨링한 신호등 데이터를 내려받아 `YOLOv8n`을 학습하고 ONNX 모델로
자동 변환한 뒤 결과를 시험하는 코드입니다.

## 1. Roboflow 내보내기

Roboflow 프로젝트에서 다음 순서로 내려받습니다.

1. 데이터셋 Version 생성
2. `Download Dataset`
3. Format은 `YOLOv8` 선택
4. `download zip to computer`로 ZIP 저장

클래스 예시는 `red`, `yellow`, `green`입니다. 좌회전 신호를 별도로 판단해야 하면
`left_red`, `left_green`처럼 프로젝트 전체에서 동일한 이름을 사용합니다.

## 2. 4070 노트북 준비

저장소를 받은 다음 이 디렉터리로 이동합니다.

```bash
cd yolo_training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

GPU가 인식되는지 확인합니다.

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

첫 번째 값이 `True`이고 GPU 이름에 RTX 4070이 표시되어야 합니다.

## 3. 바로 학습하기

Roboflow에서 받은 ZIP을 압축 해제하지 않아도 됩니다.

```bash
python train.py ~/Downloads/traffic-light.v1i.yolov8.zip
```

이미 압축을 풀었다면 그 폴더나 `data.yaml`을 지정해도 됩니다.

```bash
python train.py ~/datasets/traffic-light
python train.py ~/datasets/traffic-light/data.yaml
```

RTX 4070 권장 기본값은 YOLOv8n, 640px, 100 epochs, batch 16입니다. VRAM 여유가 있으면:

```bash
python train.py ~/Downloads/traffic-light.zip --batch 32 --cache
```

작거나 먼 신호등을 YOLOv8n이 놓치는 경우에만 YOLOv8s와 비교합니다.

```bash
python train.py ~/Downloads/traffic-light.zip \
  --model yolov8s.pt --name traffic_light_yolov8s
```

학습이 끝나면 가장 성능이 좋은 체크포인트를 자동으로 ONNX로 변환합니다. 배포에 사용할
최종 모델은 다음 위치에 생성됩니다.

```text
yolo_training/runs/traffic_light_yolov8n/weights/best.onnx
```

기본 ONNX opset은 17입니다. 입력 크기를 런타임에서 바꿔야 할 때만 `--dynamic`을 사용합니다.

```bash
python train.py ~/Downloads/traffic-light.zip --opset 17 --dynamic
```

학습 과정상 `best.pt`도 중간 산출물로 남지만, 실제 배포와 아래 추론에는 `best.onnx`를
사용합니다.

## 4. 추론하기

이미지에 추론하고 결과를 저장합니다.

```bash
python predict.py \
  --model runs/traffic_light_yolov8n/weights/best.onnx \
  --source test.jpg --save
```

영상 파일을 화면에서 실시간으로 확인합니다.

```bash
python predict.py \
  --model runs/traffic_light_yolov8n/weights/best.onnx \
  --source test.mp4 --show
```

노트북 웹캠은 `--source 0 --show`로 실행합니다.

## 데이터 분리 주의사항

같은 bag에서 연속으로 뽑은 프레임을 train/valid/test에 무작위로 섞으면 거의 동일한 이미지가
각 split에 들어가 검증 성능이 실제보다 높게 나옵니다. 가능하면 촬영한 bag 단위로 split을
나누고, 다른 거리·각도·배경·밝기의 데이터를 추가하세요.
