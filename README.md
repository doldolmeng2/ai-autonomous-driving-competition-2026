2026 전국 대학생 AI 자율주행 경진대회

## Build

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

패키지별 빌드:

```bash
colcon build --symlink-install --packages-select sensor_topic sensor_utils
colcon build --symlink-install --packages-select sensor_topic drive_control
colcon build --symlink-install --packages-select lane_offset lane_main parking
```

## PDF Topic Flow

```text
sensor_topic/camera_node -> /camera/high/image_raw
sensor_topic/camera_node -> /camera/low/image_raw
sllidar_ros2 -> /scan
sensor_topic/controller_node -> /manual_controller/joy
```

Timed lane driving:

```text
/camera/high/image_raw
-> lane_offset/seg_lane_offset_node (PIDNet)
-> /lane_offset
-> lane_main/timed_lane_main_node
-> /motor_control
-> drive_control/drive_control_node
-> /arduino/motor_command
-> sensor_topic/arduino_communication_node
```

Mission lane driving:

```text
/camera/low/image_raw
-> lane_main/traffic_light_yolo_node
-> /traffic_light_state

/mission_lane/cycle + /traffic_light_state + /scan
-> lane_main/mission_lane_main_node
-> /lane_info + /motor_control

/lane_info + /camera/high/image_raw
-> lane_offset/mission_lane_offset_node
-> /lane_offset + /mission_lane/cycle
```

Parking:

```text
/camera/high/image_raw + /camera/low/image_raw + /scan
-> parking/parking_node
-> /motor_control
-> drive_control/drive_control_node
-> /arduino/motor_command
-> sensor_topic/arduino_communication_node
```

Controller drive:

```text
/manual_controller/joy
-> sensor_utils/joy_to_motor_node
-> /motor_control
-> drive_control/drive_control_node
-> /arduino/motor_command
-> sensor_topic/arduino_communication_node
```

## Launch

센서 토픽 발행:

```bash
ros2 launch sensor_topic sensors.launch.py
```

수동 주행:

```bash
ros2 launch drive_control controller_drive.launch.py
```

시간주행:

```bash
ros2 launch lane_main seg_lane_main.launch.py
```

차선 미션:

```bash
ros2 launch lane_main mission_lane_main.launch.py
```

주차:

```bash
ros2 launch parking parking.launch.py
```

센서 시각화/캘리브레이션/bag:

```bash
ros2 launch sensor_utils sensor_visualization.launch.py
ros2 launch sensor_utils camera_calibration.launch.py
ros2 launch sensor_utils camera_pose_check.launch.py
ros2 launch sensor_utils sensors_bag.launch.py
ros2 launch sensor_utils sensors_controller_bag.launch.py
ros2 launch sensor_utils bag_visualization.launch.py
```

`sensors_controller_bag.launch.py`는 센서/컨트롤러 rosbag 기록과 함께
`/manual_controller/joy -> /motor_control -> /arduino/motor_command` 수동
주행 연결도 실행한다. 컨트롤러 축 매핑은 실차 구동 전에
`ros2 topic echo /manual_controller/joy`로 확인한다.

## Topics

| Topic | Type |
| --- | --- |
| `/camera/high/image_raw` | `sensor_msgs/Image` |
| `/camera/high/camera_info` | `sensor_msgs/CameraInfo` |
| `/camera/low/image_raw` | `sensor_msgs/Image` |
| `/camera/low/camera_info` | `sensor_msgs/CameraInfo` |
| `/scan` | `sensor_msgs/LaserScan` |
| `/manual_controller/joy` | `sensor_msgs/Joy` |
| `/lane_info` | `std_msgs/Int16` |
| `/lane_offset` | `std_msgs/Int16` |
| `/mission_lane/cycle` | `std_msgs/Int64MultiArray` (`[offset, camera_callback_start_ns]`) |
| `/traffic_light_state` | `std_msgs/Int16MultiArray` (`[state, bbox_width_px, bbox_height_px]`) |
| `/motor_control` | `std_msgs/Int16MultiArray` |
| `/arduino/motor_command` | `std_msgs/Int16MultiArray` |

## Device Notes

RPLidar A1이 `/dev/ttyUSB0`에서 `Permission denied`가 나면:

```bash
sudo usermod -aG dialout $USER
```

그 다음 로그아웃/로그인 후 다시 실행한다.
