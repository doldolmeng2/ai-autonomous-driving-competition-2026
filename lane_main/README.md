# lane_main

차선 주행 제어 패키지다. 차선 인식 결과를 받아 공통 제어 토픽으로 변환한다.

| Node | Subscribe | Publish |
| --- | --- | --- |
| `timed_lane_main_node` | `/lane_offset` | `/motor_control` |
| `traffic_light_yolo_node` | `/camera/low/image_raw` | `/traffic_light_state` |
| `mission_lane_main_node` | `/camera/high/image_raw`, `/traffic_light_state`, `/scan`, `/mission_lane/cycle` | `/lane_info`, `/motor_control` |

PDF flow:

```text
timed:   /lane_offset -> lane_main -> /motor_control -> drive_control
mission: /camera/low/image_raw -> traffic_light_yolo -> /traffic_light_state
         /camera/high/image_raw -> mission_lane_offset -> /mission_lane/cycle
         /traffic_light_state + /scan + /mission_lane/cycle
         -> mission_lane_main -> /lane_info + /motor_control -> drive_control
```

Launch:

```bash
ros2 launch lane_main timed_lane_main.launch.py
ros2 launch lane_main mission_lane_main.launch.py
```

두 실차 launch는 센서와 추론 노드를 먼저 시작한다. PIDNet/YOLO warm-up 완료와
`/camera/low/image_raw`, `/camera/high/image_raw`, `/scan`의 실제 메시지 수신을
모두 확인하면 터미널에 Enter 입력 안내를 표시한다. Enter 전에는 메인 주행
제어와 `drive_control_node`를 시작하지 않는다.

미션 launch는 YOLO bbox, 메인 노드와 PIDNet 디버그 창을 기본으로 표시하지
않는다. 필요할 때만 `debug_view:=true`를 지정한다. `/traffic_light_state`의 형식은
`std_msgs/Int16MultiArray [state, bbox_width_px, bbox_height_px]`이며 미검출 bbox는
`0, 0`이다. 디버그 모드에서는 `traffic_light_yolo_bbox` 창의 low 카메라 원본 위에
실제 bbox 위치, 클래스, 신뢰도와 크기를 표시한다. `red_light` bbox의 가로와 세로가 모두 `100px` 이상이면 기존 정지선
검출 없이 정지하고, 정지 후 `green_light`를 받으면 출발한다. 미션 메인 노드는
카메라 콜백 진입부터 `/motor_control` 발행까지의 평균 시간을 1초마다 로그로
출력한다.

신호등 YOLO는 `onnxruntime-gpu==1.23.2`의 CUDA Execution Provider로 실행하며,
CPU 전용 OpenCV는 카메라 색 변환과 `640x640` blob 전처리에만 사용한다. 기본
추론 간격은 카메라 매 프레임당 1회이고 CUDA가 활성화되지 않으면 노드 시작을
중단하여 CPU로 조용히 폴백하지 않는다.
