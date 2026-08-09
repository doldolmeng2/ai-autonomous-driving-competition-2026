import math

import cv2
import numpy as np
import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Int16, Int16MultiArray, Int64MultiArray


HIGH_IMAGE_TOPIC = '/camera/high/image_raw'
TRAFFIC_LIGHT_STATE_TOPIC = '/traffic_light_state'
SCAN_TOPIC = '/scan'
LANE_CYCLE_TOPIC = '/mission_lane/cycle'
LANE_INFO_TOPIC = '/lane_info'
LANE_CHANGE_COMPLETE_TOPIC = '/lane_change_complete'
MOTOR_CONTROL_TOPIC = '/motor_control'

######## 최대 조향각(angle임. +-45도) 및 속도(PWM. 0~255) ########
BASE_SPEED = 255
MAX_STEER = 45
##############################################################



##############  몇차선에서 출발할지 / 차선 변경 기준 ################
# 미션 시작 차선의 단일 설정값. lane_offset 노드는 /lane_info를 받아 이 값을
# 따라가므로 시작 차선을 바꿀 때는 이 상수만 수정한다.
DRIVING_MODE = '2lane'
# LiDAR 각도: 후진 0도, 오른쪽 +90도, 왼쪽 -90도, 전진 +/-180도.
# 2차선은 왼쪽(-100~-90도), 1차선은 오른쪽(+90~+100도)에서
# 지정 거리 이내 물체가 CLOSE로 잡히면 1초 뒤 차선을 변경한다.
LIDAR_RIGHT_ANGLE_MIN_DEG = 90.0
LIDAR_RIGHT_ANGLE_MAX_DEG = 100.0
LIDAR_LEFT_ANGLE_MIN_DEG = -100.0
LIDAR_LEFT_ANGLE_MAX_DEG = -90.0
LIDAR_OVERTAKE_MAX_DISTANCE_M = 1.0
LIDAR_OVERTAKE_CLEAR_DISTANCE_M = 1.2
LIDAR_DETECT_CONFIRM_SCANS = 3
LIDAR_CLEAR_CONFIRM_SCANS = 3
# CLOSE가 한 번 감지되면 이 시간 뒤에 바로 차선을 변경한다.
LIDAR_CLOSE_LANE_CHANGE_DELAY_SEC = 1.0
# 한 번의 노드 실행에서 각 방향(1->2, 2->1)으로 허용할 최대 변경 횟수.
LANE_CHANGE_MAX_PER_DIRECTION = 1
##############################################################



##################### 신호등 관련 파라미터 ######################
DEBUG_VIEW = False
TRAFFIC_DEBUG_WINDOW_NAME = 'mission_lane_traffic_light'
LIDAR_DEBUG_WINDOW_NAME = 'mission_lane_lidar_debug'
LIDAR_DEBUG_IMAGE_SIZE = 640
LIDAR_DEBUG_MAX_RANGE_M = 2.0
GREEN_STRAIGHT_DURATION_SEC = 3.0
TRAFFIC_LIGHT_STOP_BBOX_WIDTH_PX = 80
TRAFFIC_LIGHT_STOP_BBOX_HEIGHT_PX = 80

TRAFFIC_LIGHT_RED = 0
TRAFFIC_LIGHT_GREEN = 1
TRAFFIC_LIGHT_NO_LIGHT = 2

###############################################################



class MissionLaneMainNode(Node):
    """Mission lane driving node.

    PDF flow:
        /camera/high/image_raw
        /traffic_light_state: [state, bbox_width_px, bbox_height_px]
        /scan
        /mission_lane/cycle: [lane_offset, camera_callback_start_ns]
            -> mission_lane_main_node
            -> /lane_info, /motor_control
    """

    def __init__(self):
        super().__init__('mission_lane_main_node')

        self.declare_parameter('base_speed', BASE_SPEED)
        self.declare_parameter('max_steer', MAX_STEER)
        self.declare_parameter('driving_mode', DRIVING_MODE)
        self.declare_parameter('scan_topic', SCAN_TOPIC)
        self.declare_parameter(
            'lidar_right_angle_min_deg', LIDAR_RIGHT_ANGLE_MIN_DEG
        )
        self.declare_parameter(
            'lidar_right_angle_max_deg', LIDAR_RIGHT_ANGLE_MAX_DEG
        )
        self.declare_parameter(
            'lidar_left_angle_min_deg', LIDAR_LEFT_ANGLE_MIN_DEG
        )
        self.declare_parameter(
            'lidar_left_angle_max_deg', LIDAR_LEFT_ANGLE_MAX_DEG
        )
        self.declare_parameter(
            'lidar_overtake_max_distance_m', LIDAR_OVERTAKE_MAX_DISTANCE_M
        )
        self.declare_parameter(
            'lidar_overtake_clear_distance_m',
            LIDAR_OVERTAKE_CLEAR_DISTANCE_M,
        )
        self.declare_parameter(
            'lidar_detect_confirm_scans', LIDAR_DETECT_CONFIRM_SCANS
        )
        self.declare_parameter(
            'lidar_clear_confirm_scans', LIDAR_CLEAR_CONFIRM_SCANS
        )
        self.declare_parameter(
            'lidar_close_lane_change_delay_sec',
            LIDAR_CLOSE_LANE_CHANGE_DELAY_SEC,
        )
        self.declare_parameter(
            'lane_change_max_per_direction',
            LANE_CHANGE_MAX_PER_DIRECTION,
        )
        self.declare_parameter('debug_view', DEBUG_VIEW)
        self.declare_parameter(
            'traffic_debug_window_name', TRAFFIC_DEBUG_WINDOW_NAME
        )
        self.declare_parameter('lidar_debug_window_name', LIDAR_DEBUG_WINDOW_NAME)
        self.declare_parameter('lidar_debug_image_size', LIDAR_DEBUG_IMAGE_SIZE)
        self.declare_parameter(
            'lidar_debug_max_range_m', LIDAR_DEBUG_MAX_RANGE_M
        )
        self.declare_parameter(
            'green_straight_duration_sec', GREEN_STRAIGHT_DURATION_SEC
        )
        self.declare_parameter(
            'traffic_light_stop_bbox_width_px',
            TRAFFIC_LIGHT_STOP_BBOX_WIDTH_PX,
        )
        self.declare_parameter(
            'traffic_light_stop_bbox_height_px',
            TRAFFIC_LIGHT_STOP_BBOX_HEIGHT_PX,
        )

        self.base_speed = int(self.get_parameter('base_speed').value)
        self.max_steer = int(self.get_parameter('max_steer').value)
        driving_mode = str(self.get_parameter('driving_mode').value).lower()
        if driving_mode not in ('1lane', '2lane'):
            self.get_logger().warn(
                f"Unknown driving_mode='{driving_mode}'; using '2lane'"
            )
            driving_mode = '2lane'
        self.lane_number = 1 if driving_mode == '1lane' else 2
        self.scan_topic = str(self.get_parameter('scan_topic').value)
        self.lidar_right_angle_min_deg = float(
            self.get_parameter('lidar_right_angle_min_deg').value
        )
        self.lidar_right_angle_max_deg = float(
            self.get_parameter('lidar_right_angle_max_deg').value
        )
        self.lidar_left_angle_min_deg = float(
            self.get_parameter('lidar_left_angle_min_deg').value
        )
        self.lidar_left_angle_max_deg = float(
            self.get_parameter('lidar_left_angle_max_deg').value
        )
        self.lidar_overtake_max_distance_m = max(
            0.01,
            float(self.get_parameter('lidar_overtake_max_distance_m').value),
        )
        self.lidar_overtake_clear_distance_m = max(
            self.lidar_overtake_max_distance_m,
            float(
                self.get_parameter('lidar_overtake_clear_distance_m').value
            ),
        )
        self.lidar_detect_confirm_scans = max(
            1, int(self.get_parameter('lidar_detect_confirm_scans').value)
        )
        self.lidar_clear_confirm_scans = max(
            1, int(self.get_parameter('lidar_clear_confirm_scans').value)
        )
        self.lidar_close_lane_change_delay_sec = max(
            0.0,
            float(
                self.get_parameter('lidar_close_lane_change_delay_sec').value
            ),
        )
        self.lane_change_max_per_direction = max(
            0,
            int(self.get_parameter('lane_change_max_per_direction').value),
        )
        self.debug_view = bool(self.get_parameter('debug_view').value)
        self.traffic_debug_window_name = str(
            self.get_parameter('traffic_debug_window_name').value
        )
        self.lidar_debug_window_name = str(
            self.get_parameter('lidar_debug_window_name').value
        )
        self.lidar_debug_image_size = max(
            320, int(self.get_parameter('lidar_debug_image_size').value)
        )
        self.lidar_debug_max_range_m = max(
            self.lidar_overtake_max_distance_m,
            float(self.get_parameter('lidar_debug_max_range_m').value),
        )
        self.green_straight_duration_sec = max(
            0.0,
            float(self.get_parameter('green_straight_duration_sec').value),
        )
        self.traffic_light_stop_bbox_width_px = max(
            1,
            int(self.get_parameter('traffic_light_stop_bbox_width_px').value),
        )
        self.traffic_light_stop_bbox_height_px = max(
            1,
            int(self.get_parameter('traffic_light_stop_bbox_height_px').value),
        )

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        self.motor_pub = self.create_publisher(
            Int16MultiArray, MOTOR_CONTROL_TOPIC, 10
        )
        self.lane_info_pub = self.create_publisher(Int16, LANE_INFO_TOPIC, 10)
        self.create_subscription(
            Image, HIGH_IMAGE_TOPIC, self.high_image_callback, qos
        )
        self.create_subscription(
            Int16MultiArray,
            TRAFFIC_LIGHT_STATE_TOPIC,
            self.traffic_light_state_callback,
            10,
        )
        self.create_subscription(LaserScan, self.scan_topic, self.scan_callback, qos)
        self.create_subscription(
            Int64MultiArray, LANE_CYCLE_TOPIC, self.lane_offset_callback, 10
        )
        self.create_subscription(
            Int16,
            LANE_CHANGE_COMPLETE_TOPIC,
            self.lane_change_complete_callback,
            10,
        )

        self.traffic_light_state = TRAFFIC_LIGHT_NO_LIGHT
        self.traffic_light_bbox_size = (0, 0)
        self.red_stop_active = False
        self.green_straight_active = False
        self.green_straight_deadline_ns = None
        self.last_lane_offset = None
        self.lane_change_armed = False
        self.lane_change_deadline_ns = None
        self.detect_sample_count = 0
        self.clear_sample_count = 0
        self.lidar_object_detected = False
        self.lidar_sector_state = 'NO DATA'
        self.lidar_sector_min_distance = None
        self.lidar_sector_point_count = 0
        self.latest_scan = None
        self.pending_lane_change_target = None
        self.lane_change_counts = {(1, 2): 0, (2, 1): 0}
        self.cycle_duration_sum_sec = 0.0
        self.cycle_duration_count = 0
        self.cycle_log_window_start_ns = None
        # lane_offset 노드가 어느 순서로 시작해도 현재 모드를 받을 수 있도록
        # 주기적으로 lane_info를 발행한다.
        self.create_timer(0.2, self.publish_lane_info)
        self.create_timer(0.05, self.update_green_straight_mode)
        self.create_timer(0.05, self.update_lane_change_timer)

        self.get_logger().info(
            f'Subscribing {HIGH_IMAGE_TOPIC}, {TRAFFIC_LIGHT_STATE_TOPIC}, '
            f'{self.scan_topic}, '
            f'{LANE_CYCLE_TOPIC}; publishing {LANE_INFO_TOPIC}, '
            f'{MOTOR_CONTROL_TOPIC}; starting in {self.driving_mode}; '
            f'red stop bbox threshold='
            f'{self.traffic_light_stop_bbox_width_px}x'
            f'{self.traffic_light_stop_bbox_height_px}px'
        )

    @property
    def driving_mode(self):
        return f'{self.lane_number}lane'

    def traffic_light_state_callback(self, msg):
        if len(msg.data) < 3:
            self.get_logger().warn(
                f'Ignoring malformed traffic light message: {list(msg.data)}',
                throttle_duration_sec=2.0,
            )
            return
        state = int(msg.data[0])
        if state not in (
            TRAFFIC_LIGHT_NO_LIGHT,
            TRAFFIC_LIGHT_RED,
            TRAFFIC_LIGHT_GREEN,
        ):
            self.get_logger().warn(
                f'Ignoring invalid traffic light state: {state}',
                throttle_duration_sec=2.0,
            )
            return
        self.traffic_light_state = state
        self.traffic_light_bbox_size = (
            max(0, int(msg.data[1])),
            max(0, int(msg.data[2])),
        )
        bbox_width, bbox_height = self.traffic_light_bbox_size
        stop_bbox_reached = (
            bbox_width >= self.traffic_light_stop_bbox_width_px
            and bbox_height >= self.traffic_light_stop_bbox_height_px
        )

        # 정지선 검출 대신 low 카메라의 red_light bbox 크기로 정지한다.
        if (
            state == TRAFFIC_LIGHT_RED
            and stop_bbox_reached
            and not self.red_stop_active
        ):
            self.red_stop_active = True
            self.reset_lane_change_delay()
            self.cancel_green_straight_mode()
            self.publish_motor_command(0, 0)
            self.get_logger().info(
                f'YOLO red_light bbox={bbox_width}x{bbox_height}px reached '
                f'{self.traffic_light_stop_bbox_width_px}x'
                f'{self.traffic_light_stop_bbox_height_px}px: STOP'
            )

        # bbox 기준으로 멈춘 뒤 green_light가 오면 기존 3초 직진 출발을 수행한다.
        if state == TRAFFIC_LIGHT_GREEN and self.red_stop_active:
            self.red_stop_active = False
            self.get_logger().info('YOLO green_light after red: GO')
            self.start_green_straight_mode()

    def high_image_callback(self, msg):
        """Display mission state on the high camera when debugging is enabled."""
        if not self.debug_view:
            return

        frame = self.to_bgr(msg)
        if frame is None:
            return
        self.show_traffic_debug(frame)

    def scan_callback(self, msg):
        """Use the current lane's side sector to detect an overtaken object."""
        self.latest_scan = msg
        close, clear, min_distance, point_count = self.observe_overtake_sector(msg)
        self.lidar_object_detected = close
        self.lidar_sector_state = 'CLOSE' if close else 'CLEAR' if clear else 'MID'
        self.lidar_sector_min_distance = min_distance
        self.lidar_sector_point_count = point_count
        self.update_lane_change(close, clear)
        if self.debug_view:
            self.show_lidar_debug(msg)

    def observe_overtake_sector(self, msg):
        angle_min_deg, angle_max_deg = self.active_lidar_sector_deg()
        distances = []
        usable_max = float(msg.range_max)
        for index, raw_distance in enumerate(msg.ranges):
            distance = float(raw_distance)
            if not math.isfinite(distance):
                continue
            if distance < float(msg.range_min) or distance > usable_max:
                continue
            angle = float(msg.angle_min) + index * float(msg.angle_increment)
            angle_deg = math.degrees(math.atan2(math.sin(angle), math.cos(angle)))
            if angle_min_deg <= angle_deg <= angle_max_deg:
                distances.append(distance)

        if not distances:
            return False, True, None, 0
        min_distance = min(distances)
        close = min_distance <= self.lidar_overtake_max_distance_m
        clear = min_distance > self.lidar_overtake_clear_distance_m
        return close, clear, min_distance, len(distances)

    def active_lidar_sector_deg(self):
        if self.lane_number == 2:
            return self.lidar_left_angle_min_deg, self.lidar_left_angle_max_deg
        return self.lidar_right_angle_min_deg, self.lidar_right_angle_max_deg

    def update_lane_change(self, close, _clear):
        """Latch the first CLOSE observation and change lanes one second later."""
        if self.red_stop_active:
            self.reset_lane_change_delay()
            return False

        if self.pending_lane_change_target is not None:
            # 초 단위 쿨다운 대신, offset 노드가 목표 차선의 색상 경계
            # 흰 실선을 확인할 때까지 다음 차선 변경 판정을 잠근다.
            self.reset_lane_change_delay()
            return False

        transition = (
            self.lane_number,
            1 if self.lane_number == 2 else 2,
        )
        if not self.lane_change_direction_available(transition):
            self.reset_lane_change_delay()
            return False

        if close and self.lane_change_deadline_ns is None:
            self.lane_change_armed = True
            self.lane_change_deadline_ns = (
                self.get_clock().now().nanoseconds
                + int(self.lidar_close_lane_change_delay_sec * 1_000_000_000)
            )
            sector_min, sector_max = self.active_lidar_sector_deg()
            self.get_logger().info(
                f'{self.driving_mode}: LiDAR CLOSE in '
                f'{sector_min:+.0f}..{sector_max:+.0f} deg within '
                f'{self.lidar_overtake_max_distance_m:.2f} m; changing lane in '
                f'{self.lidar_close_lane_change_delay_sec:.1f} s'
            )
        return False

    def update_lane_change_timer(self):
        if self.lane_change_deadline_ns is None:
            return False
        if self.red_stop_active:
            self.reset_lane_change_delay()
            return False
        if self.get_clock().now().nanoseconds < self.lane_change_deadline_ns:
            return False
        if self.pending_lane_change_target is not None:
            self.reset_lane_change_delay()
            return False

        transition = (
            self.lane_number,
            1 if self.lane_number == 2 else 2,
        )
        if not self.lane_change_direction_available(transition):
            self.reset_lane_change_delay()
            return False

        previous_mode = self.driving_mode
        self.lane_number = transition[1]
        self.lane_change_counts[transition] += 1
        self.pending_lane_change_target = self.lane_number
        self.reset_lane_change_delay()
        self.publish_lane_info()
        self.get_logger().info(
            f'Lane change trigger: {self.lidar_close_lane_change_delay_sec:.1f} s '
            'elapsed after LiDAR CLOSE; '
            f'{previous_mode} -> {self.driving_mode}'
        )
        return True

    def reset_lane_change_delay(self):
        self.lane_change_armed = False
        self.lane_change_deadline_ns = None
        self.detect_sample_count = 0
        self.clear_sample_count = 0

    def lane_change_direction_available(self, transition=None):
        """지정 방향의 차선 변경 횟수가 허용 범위 안인지 확인한다."""
        if transition is None:
            transition = (
                self.lane_number,
                1 if self.lane_number == 2 else 2,
            )
        return (
            self.lane_change_counts[transition]
            < self.lane_change_max_per_direction
        )

    def lane_change_complete_callback(self, msg):
        """Unlock changes after offset acquires the destination boundary line."""
        completed_lane = int(msg.data)
        if completed_lane != self.pending_lane_change_target:
            return
        self.pending_lane_change_target = None
        self.reset_lane_change_delay()
        self.get_logger().info(
            f'Lane {completed_lane} boundary line acquired; '
            'next lane-change detection unlocked'
        )

    def lane_offset_callback(self, msg):
        if len(msg.data) < 2:
            self.get_logger().warn(
                f'Ignoring malformed mission lane cycle: {list(msg.data)}',
                throttle_duration_sec=2.0,
            )
            return
        offset = int(msg.data[0])
        cycle_start_ns = int(msg.data[1])
        self.last_lane_offset = offset
        if self.red_stop_active:
            self.publish_motor_command(0, 0)
        elif self.green_straight_active:
            if self.green_straight_deadline_ns is None:
                self.green_straight_deadline_ns = (
                    self.get_clock().now().nanoseconds
                    + int(self.green_straight_duration_sec * 1_000_000_000)
                )
                self.get_logger().info(
                    f'Fresh lane offset received after green; holding steer=0 '
                    f'for {self.green_straight_duration_sec:.1f} seconds'
                )
            self.publish_motor_command(0, self.base_speed)
        else:
            self.publish_lane_offset_command(offset)

        self.record_cycle_duration(cycle_start_ns)

    def record_cycle_duration(self, cycle_start_ns):
        """Log one-second averages from camera callback to motor publication."""
        now_ns = self.get_clock().now().nanoseconds
        if cycle_start_ns <= 0 or cycle_start_ns > now_ns:
            return

        duration_sec = (now_ns - cycle_start_ns) / 1_000_000_000.0
        self.cycle_duration_sum_sec += duration_sec
        self.cycle_duration_count += 1
        if self.cycle_log_window_start_ns is None:
            self.cycle_log_window_start_ns = now_ns
            return
        if now_ns - self.cycle_log_window_start_ns < 1_000_000_000:
            return

        average_sec = self.cycle_duration_sum_sec / self.cycle_duration_count
        self.get_logger().info(
            f'Mission lane cycle average: {average_sec:.4f} s '
            f'(camera callback -> motor command, '
            f'n={self.cycle_duration_count})'
        )
        self.cycle_duration_sum_sec = 0.0
        self.cycle_duration_count = 0
        self.cycle_log_window_start_ns = now_ns

    def start_green_straight_mode(self):
        """초록 출발 후 새 차선 입력을 기다리며 조향 0으로 직진한다."""
        self.green_straight_active = True
        self.green_straight_deadline_ns = None
        self.publish_motor_command(0, self.base_speed)

    def cancel_green_straight_mode(self):
        self.green_straight_active = False
        self.green_straight_deadline_ns = None

    def update_green_straight_mode(self):
        """새 lane_offset 수신 후 3초가 지나면 중앙선 추적을 재개한다."""
        if not self.green_straight_active:
            return
        if self.red_stop_active or self.green_straight_deadline_ns is None:
            return
        if self.get_clock().now().nanoseconds < self.green_straight_deadline_ns:
            return

        self.cancel_green_straight_mode()
        self.get_logger().info(
            'Green straight interval complete; resuming lane tracking'
        )
        if self.last_lane_offset is not None:
            self.publish_lane_offset_command(self.last_lane_offset)

    def publish_lane_offset_command(self, offset):
        steer = offset
        steer = max(-self.max_steer, min(self.max_steer, steer))
        self.publish_motor_command(steer, self.base_speed)

    def publish_motor_command(self, steer, speed):
        command = Int16MultiArray()
        command.data = [int(steer), int(speed)]
        self.motor_pub.publish(command)

    def show_traffic_debug(self, frame):
        """Show the bbox-based traffic-light stopping state."""
        debug = frame.copy()
        _, width = frame.shape[:2]
        traffic_text, traffic_color = self.format_traffic_light_debug()
        bbox_width, bbox_height = self.traffic_light_bbox_size
        bbox_ready = (
            bbox_width >= self.traffic_light_stop_bbox_width_px
            and bbox_height >= self.traffic_light_stop_bbox_height_px
        )
        cv2.rectangle(debug, (0, 0), (width - 1, 72), (0, 0, 0), -1)
        cv2.putText(
            debug,
            traffic_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            traffic_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            debug,
            f'BBOX STOP: {"STOPPED" if self.red_stop_active else "READY" if bbox_ready else "WAIT"} '
            f'(threshold={self.traffic_light_stop_bbox_width_px}x'
            f'{self.traffic_light_stop_bbox_height_px}px)',
            (10, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(self.traffic_debug_window_name, debug)
        cv2.waitKey(1)

    def publish_lane_info(self):
        lane_info = Int16()
        lane_info.data = self.lane_number
        self.lane_info_pub.publish(lane_info)

    def format_lidar_distance(self):
        if self.lidar_sector_min_distance is None:
            return '--'
        return f'{self.lidar_sector_min_distance:.2f}m'

    def format_traffic_light_debug(self):
        labels = {
            TRAFFIC_LIGHT_RED: ('RED', (0, 0, 255)),
            TRAFFIC_LIGHT_GREEN: ('GREEN', (0, 255, 0)),
            TRAFFIC_LIGHT_NO_LIGHT: ('NO LIGHT', (180, 180, 180)),
        }
        label, color = labels.get(
            self.traffic_light_state, ('UNKNOWN', (0, 165, 255))
        )
        bbox_width, bbox_height = self.traffic_light_bbox_size
        return (
            f'YOLO LIGHT: {label}  bbox={bbox_width}x{bbox_height}px (low cam)',
            color,
        )

    def show_lidar_debug(self, msg):
        """Draw all scan points and overlay only the active overtake sector."""
        size = self.lidar_debug_image_size
        center = size // 2
        scale = size * 0.44 / self.lidar_debug_max_range_m
        image = np.zeros((size, size, 3), dtype=np.uint8)

        # 현재 차선에서 쓰는 10도 구간만 표시한다. 1.0m 영역은 CLEAR
        # 판정 경계, 그 안의 0.7m 영역은 CLOSE 판정 범위다.
        angle_min_deg, angle_max_deg = self.active_lidar_sector_deg()
        overlay = image.copy()
        self.fill_lidar_sector(
            overlay,
            center,
            scale,
            angle_min_deg,
            angle_max_deg,
            self.lidar_overtake_clear_distance_m,
            (0, 120, 160),
        )
        self.fill_lidar_sector(
            overlay,
            center,
            scale,
            angle_min_deg,
            angle_max_deg,
            self.lidar_overtake_max_distance_m,
            (0, 0, 220),
        )
        cv2.addWeighted(overlay, 0.28, image, 0.72, 0.0, image)

        for distance_m, color in (
            (self.lidar_overtake_max_distance_m, (0, 80, 255)),
            (self.lidar_overtake_clear_distance_m, (0, 200, 255)),
        ):
            arc = self.lidar_arc_points(
                center, scale, angle_min_deg, angle_max_deg, distance_m
            )
            cv2.polylines(image, [arc], False, color, 2, cv2.LINE_AA)

        nearest_point = None
        nearest_distance = math.inf
        for index, raw_distance in enumerate(msg.ranges):
            distance = float(raw_distance)
            if not math.isfinite(distance):
                continue
            if distance < float(msg.range_min) or distance > min(
                float(msg.range_max), self.lidar_debug_max_range_m
            ):
                continue
            angle = float(msg.angle_min) + index * float(msg.angle_increment)
            angle = math.atan2(math.sin(angle), math.cos(angle))
            angle_deg = math.degrees(angle)
            in_sector = angle_min_deg <= angle_deg <= angle_max_deg
            point = self.lidar_pixel(center, scale, angle, distance)
            color = (100, 100, 100)
            radius = 1
            if in_sector:
                if distance <= self.lidar_overtake_max_distance_m:
                    color = (0, 0, 255)
                elif distance <= self.lidar_overtake_clear_distance_m:
                    color = (0, 255, 255)
                else:
                    color = (255, 180, 0)
                radius = 2
                if distance < nearest_distance:
                    nearest_distance = distance
                    nearest_point = point
            cv2.circle(image, point, radius, color, -1)

        if nearest_point is not None:
            cv2.circle(image, nearest_point, 7, (255, 255, 255), 2)
        cv2.line(image, (center, 16), (center, size - 16), (50, 50, 50), 1)
        cv2.line(image, (16, center), (size - 16, center), (50, 50, 50), 1)
        cv2.circle(image, (center, center), 7, (0, 255, 0), -1)
        cv2.arrowedLine(
            image, (center, center), (center, 28), (0, 255, 0), 2, tipLength=0.1
        )

        traffic_text, traffic_color = self.format_traffic_light_debug()
        lines = [
            (traffic_text, traffic_color),
            (
                f'{self.driving_mode}: '
                f'{angle_min_deg:+.0f}..{angle_max_deg:+.0f} deg',
                (230, 230, 230),
            ),
            (
                f'min={self.format_lidar_distance()}  '
                f'state={self.lidar_sector_state}',
                (230, 230, 230),
            ),
            (
                f'CLOSE <= {self.lidar_overtake_max_distance_m:.2f}m  '
                f'CLEAR > {self.lidar_overtake_clear_distance_m:.2f}m',
                (230, 230, 230),
            ),
            (
                'REAR 0 | RIGHT +90 | FRONT +/-180 | LEFT -90',
                (230, 230, 230),
            ),
        ]
        for index, (text, color) in enumerate(lines):
            cv2.putText(
                image, text, (14, 24 + index * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1,
                cv2.LINE_AA,
            )
        cv2.imshow(self.lidar_debug_window_name, image)
        cv2.waitKey(1)

    @staticmethod
    def lidar_pixel(center, scale, angle, distance):
        return (
            int(round(center + math.sin(angle) * distance * scale)),
            int(round(center + math.cos(angle) * distance * scale)),
        )

    def lidar_arc_points(
        self, center, scale, angle_min_deg, angle_max_deg, distance
    ):
        return np.array([
            self.lidar_pixel(center, scale, math.radians(angle_deg), distance)
            for angle_deg in np.linspace(angle_min_deg, angle_max_deg, 32)
        ], dtype=np.int32)

    def fill_lidar_sector(
        self, image, center, scale, angle_min_deg, angle_max_deg, distance, color
    ):
        arc = self.lidar_arc_points(
            center, scale, angle_min_deg, angle_max_deg, distance
        )
        polygon = np.vstack((np.array([[center, center]], dtype=np.int32), arc))
        cv2.fillPoly(image, [polygon], color)

    def to_bgr(self, msg):
        data = np.frombuffer(msg.data, dtype=np.uint8)
        try:
            if msg.encoding in ('yuv422_yuy2', 'yuyv', 'yuyv422'):
                yuyv = data.reshape((msg.height, msg.width, 2))
                return cv2.cvtColor(yuyv, cv2.COLOR_YUV2BGR_YUY2)
            if msg.encoding in ('bgr8', '8UC3'):
                return data.reshape((msg.height, msg.width, 3))
            if msg.encoding == 'rgb8':
                rgb = data.reshape((msg.height, msg.width, 3))
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if msg.encoding in ('mono8', '8UC1'):
                mono = data.reshape((msg.height, msg.width))
                return cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)
        except ValueError as error:
            self.get_logger().warn(
                f'Invalid low camera image buffer: {error}',
                throttle_duration_sec=5.0,
            )
            return None

        self.get_logger().warn(
            f'Unsupported low camera encoding: {msg.encoding}',
            throttle_duration_sec=5.0,
        )
        return None

    def destroy_node(self):
        if self.debug_view:
            cv2.destroyAllWindows()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MissionLaneMainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
