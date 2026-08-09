# 세그멘테이션 차선 인식

색상 임계값(`color_profiles.yaml`) 대신 딥러닝 세그멘테이션으로 차선을 찾는다.
장소마다 임계값을 다시 잡을 필요가 없다.

**주행 로직은 하나도 바뀌지 않았다.** BEV 워프, 초록 매트 검증, 중앙선 폴백,
점프 제한, 스무딩 전부 기존 `timed_lane_offset_node` 그대로다. 인식만 바뀐다.

## 바로 실행

```bash
# 1) 최초 1회 - PIDNet 모델 정의 받기
cd ~/ros2_ws/src/ai-autonomous-driving-competition-2026/lane_seg
bash setup_pidnet.sh

# 2) 빌드
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash

# 3) 실행 (기존 timed_lane_main.launch.py 와 같은 구성)
ros2 launch lane_main seg_lane_main.launch.py
```

시작 로그에 이 줄이 뜨면 정상이다.

```
[seg_lane_offset_node]: 세그멘테이션 준비 완료 (0.3s 워밍업), 모델=lane_pidnet_s.pt,
                        클래스=['background','road','lane_solid','lane_dashed','green_mat','light_gray']
```

대신 **`색 임계값 경로로 전환한다`** 가 뜨면 모델 로딩에 실패해서 기존 방식으로
돌아간 상태다. 주행은 되지만 세그멘테이션은 안 쓰인다.

## 런치 인자

```bash
ros2 launch lane_main seg_lane_main.launch.py --show-args
```

| 인자 | 기본값 | 설명 |
|---|---|---|
| `model_path` | 자동 | 비우면 `lane_seg/models/lane_pidnet_s.pt` |
| `dataset_info` | 자동 | 모델과 짝인 클래스 정의 |
| `lane_seg_root` | 자동 | 저장소 안에서 찾는다 |
| `device` | `cuda` | |
| `debug_view` | `false` | OpenCV 디버그 창. 주행 중엔 끌 것 |
| `fallback_to_color` | `true` | 추론 실패 시 색 임계값으로 자동 전환 |

## 어떻게 붙어 있나

`seg_lane_offset_node` 는 `timed_lane_offset_node` 를 **상속**해서
`segment_colors()` **한 메서드만** 오버라이드한다.

원본의 `segment_colors()` 는 클래스마다 고정된 BGR 색을 칠한 이미지를
돌려주고, 그 뒤 단계(BEV 워프, 흰색/초록 마스크 추출, 디버그 시각화)는
전부 그 색을 기준으로 동작한다. 그래서 모델 출력을 **같은 색으로** 칠해
돌려주면 나머지가 그대로 돈다.

```
모델 클래스        ->  원본이 쓰던 색
lane_solid          \
lane_dashed          >  (255,255,255)  흰색
green_mat            ->  (0,255,0)      초록
road                 ->  (105,105,105)  dark_gray
light_gray           ->  (211,211,211)  light_gray
background           ->  (0,0,0)        미분류
```

기존 노드 파일은 건드리지 않았고, 원본 로직이 나중에 고쳐지면 이 노드도
자동으로 따라간다.

### 안전장치

**워밍업** — 첫 추론은 cuDNN 벤치마크와 CUDA 컨텍스트 초기화 때문에 오래
걸린다. 노드 시작 시 더미 프레임으로 미리 치른다. 이게 없으면 출발 직후
수 초에서 십수 초간 조향이 멈춘다.

**자동 폴백** — 모델 로딩이나 추론이 실패하면 기존 색 임계값 경로로 전환하고
에러를 남긴다. 주행 중 GPU 문제로 노드가 죽지 않는다.
`fallback_to_color:=false` 로 끄면 예외가 그대로 올라간다.

## 클래스

| id | 이름 | 설명 |
|---|---|---|
| 0 | `background` | 주행 판단에 안 쓰는 것 (트랙 밖, 횡단보도, 정지선, 장애물) |
| 1 | `road` | 어두운 회색 주행 노면 |
| 2 | `lane_solid` | 흰색 실선 |
| 3 | `lane_dashed` | 흰색 중앙 점선 |
| 4 | `green_mat` | 도로 오른쪽 초록 영역 |
| 5 | `light_gray` | 도로 왼쪽 밝은 회색 영역 |

**`dataset_info.json` 을 모델과 떼어놓지 말 것.** 클래스 이름과 **순서**가
거기 있고, 순서가 학습 때와 다르면 예측 해석이 통째로 어긋난다.

## 성능

성균관대 / 라이온스홀 / 융합교육관 3개 장소 426장으로 학습
(train 268 / val 79 / test 79). PIDNet-S, Cityscapes 사전학습에서 fine-tune.

| | mIoU |
|---|---|
| 전체 val | 0.9097 |
| 성균관대 | **0.9288** |
| 라이온스홀 | 0.9077 |
| 융합교육관 | 0.8700 |

성균관대 클래스별 IoU: `road` 0.996, `green_mat` 0.981, `lane_solid` 0.937,
`light_gray` 0.955, `lane_dashed` 0.852, `background` 0.851.

**속도**: RTX 5070에서 12.2ms 평균 / 20.6ms 최대 (순수 PyTorch, TensorRT 미적용).
카메라 21fps 기준 프레임 예산 47ms 안에 들어온다. 주행 노트북(5060)에서는
아직 측정하지 않았다.

> test 79장은 아직 열지 않았다. 위 숫자는 val 기준이고, val 은 체크포인트
> 선택에 쓰였으므로 약간 낙관적이다.

## 코드에서 직접 쓰기

노드 말고 다른 곳에서 쓰고 싶다면:

```python
import sys
sys.path.insert(0, '<repo>/lane_seg')
from dsbuild.segmenter import LaneSegmenter

seg = LaneSegmenter('models/lane_pidnet_s.pt', 'models/dataset_info.json')
pred = seg.predict(frame_bgr)          # (H, W) uint8, 값 = 클래스 id
white, green = seg.lane_masks(pred)    # 0/255 uint8
m = seg.masks(pred)                    # {'lane_solid': mask, ...}
```

## 저장소에 없는 것

| 항목 | 이유 |
|---|---|
| `PIDNet/` | 574MB 별도 저장소. `setup_pidnet.sh` 가 받아온다 |
| 학습 데이터셋, bag | 용량. 필요하면 팀 내부로 공유 |
| 데이터셋 제작·학습 도구 | 이 브랜치 범위 밖 |

포함된 건 **주행에 필요한 것만**이다 — 노드, 런치, 모델, 추론 래퍼.
