"""Convert target steering/speed into Arduino-ready motor PWM commands.

This node never opens a serial port. sensor_topic's Arduino communication node
exclusively owns the device and consumes /arduino/motor_command.
"""

from collections import deque
from statistics import median

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int16, Int16MultiArray

MOTOR_CONTROL_TOPIC = '/motor_control'
ARDUINO_COMMAND_TOPIC = '/arduino/motor_command'
STEERING_RAW_TOPIC = '/arduino/steering_raw'
COMMAND_RATE = 20.0
INPUT_TIMEOUT = 0.5
STEERING_FEEDBACK_TIMEOUT = 0.5
MAX_DRIVE_PWM = 230
DRIVE_ACCEL_PWM_PER_SEC = 300.0
DRIVE_DECEL_PWM_PER_SEC = 400.0
STEER_PWM = 150
STEER_MAX_ANGLE_DEG = 45.0
STEER_ANGLE_TOLERANCE_DEG = 1.0
STEER_RAW_LEFT = 550  # STEER_RAW_LEFT = 530
STEER_RAW_CENTER = 485  # STEER_RAW_CENTER = 455
STEER_RAW_RIGHT = 420  # STEER_RAW_RIGHT = 380
AUTO_CENTER_ON_START = True
CENTER_CALIB_SEC = 0.5
CENTER_CALIB_TIMEOUT_SEC = 5.0
STEER_LEFT_OFFSET_RAW = 100
STEER_RIGHT_OFFSET_RAW = 100
STEER_RAW_MEDIAN_WINDOW = 5
# Time-trial lane driving PID.
TIMED_STEER_PID_KP = 7.5
TIMED_STEER_PID_KI = 0.0
TIMED_STEER_PID_KD = 0.8
# Mission lane driving PID. Tune these independently from the timed profile.
MISSION_STEER_PID_KP = 7.5
MISSION_STEER_PID_KI = 0.0
MISSION_STEER_PID_KD = 0.8
STEER_PID_INTEGRAL_LIMIT_PWM = 30.0
STEER_PID_DERIVATIVE_FILTER_ALPHA = 0.25
STEER_MIN_PWM = 40
# The parking controller publishes an already-calculated steering target.  Its
# low-gain proportional loop avoids amplifying a small target update into a
# large steering-motor correction while retaining raw-angle feedback.
PARKING_STEER_PID_KP = 4.0
PARKING_STEER_PID_KI = 0.0
PARKING_STEER_PID_KD = 0.0
STEER_PID_PROFILE = 'timed'
STEER_PID_PROFILES = {
    'timed': (
        TIMED_STEER_PID_KP,
        TIMED_STEER_PID_KI,
        TIMED_STEER_PID_KD,
    ),
    'mission': (
        MISSION_STEER_PID_KP,
        MISSION_STEER_PID_KI,
        MISSION_STEER_PID_KD,
    ),
    'parking': (
        PARKING_STEER_PID_KP,
        PARKING_STEER_PID_KI,
        PARKING_STEER_PID_KD,
    ),
}


def steer_pid_gains(profile):
    """Return the configured gains for a named driving profile."""
    normalized = str(profile).strip().lower()
    try:
        return normalized, STEER_PID_PROFILES[normalized]
    except KeyError as error:
        raise ValueError(
            f'Unknown steer_pid_profile {profile!r}; expected one of '
            f'{sorted(STEER_PID_PROFILES)}'
        ) from error


class DriveControlNode(Node):
    """Translate /motor_control targets into steering and drive PWM."""

    def __init__(self):
        super().__init__('drive_control_node')
        self.declare_parameter('motor_control_topic', MOTOR_CONTROL_TOPIC)
        self.declare_parameter('arduino_command_topic', ARDUINO_COMMAND_TOPIC)
        self.declare_parameter('steering_raw_topic', STEERING_RAW_TOPIC)
        self.declare_parameter('command_rate_hz', COMMAND_RATE)
        self.declare_parameter('input_timeout_sec', INPUT_TIMEOUT)
        self.declare_parameter(
            'steering_feedback_timeout_sec',
            STEERING_FEEDBACK_TIMEOUT,
        )
        self.declare_parameter('max_drive_pwm', MAX_DRIVE_PWM)
        self.declare_parameter(
            'drive_accel_pwm_per_sec', DRIVE_ACCEL_PWM_PER_SEC
        )
        self.declare_parameter(
            'drive_decel_pwm_per_sec', DRIVE_DECEL_PWM_PER_SEC
        )
        self.declare_parameter('steer_pwm', STEER_PWM)
        self.declare_parameter('steer_max_angle_deg', STEER_MAX_ANGLE_DEG)
        self.declare_parameter(
            'steer_angle_tolerance_deg',
            STEER_ANGLE_TOLERANCE_DEG,
        )
        self.declare_parameter('steer_raw_left', STEER_RAW_LEFT)
        self.declare_parameter('steer_raw_center', STEER_RAW_CENTER)
        self.declare_parameter('steer_raw_right', STEER_RAW_RIGHT)
        self.declare_parameter('auto_center_on_start', AUTO_CENTER_ON_START)
        self.declare_parameter('center_calib_sec', CENTER_CALIB_SEC)
        self.declare_parameter(
            'center_calib_timeout_sec', CENTER_CALIB_TIMEOUT_SEC
        )
        self.declare_parameter(
            'steer_left_offset_raw', STEER_LEFT_OFFSET_RAW
        )
        self.declare_parameter(
            'steer_right_offset_raw', STEER_RIGHT_OFFSET_RAW
        )
        self.declare_parameter(
            'steer_raw_median_window', STEER_RAW_MEDIAN_WINDOW
        )
        self.declare_parameter('steer_pid_profile', STEER_PID_PROFILE)
        self.steer_pid_profile, profile_gains = steer_pid_gains(
            self.get_parameter('steer_pid_profile').value
        )
        self.declare_parameter('steer_pid_kp', profile_gains[0])
        self.declare_parameter('steer_pid_ki', profile_gains[1])
        self.declare_parameter('steer_pid_kd', profile_gains[2])
        self.declare_parameter(
            'steer_pid_integral_limit_pwm',
            STEER_PID_INTEGRAL_LIMIT_PWM,
        )
        self.declare_parameter(
            'steer_pid_derivative_filter_alpha',
            STEER_PID_DERIVATIVE_FILTER_ALPHA,
        )
        self.declare_parameter('steer_min_pwm', STEER_MIN_PWM)
        self.motor_control_topic = str(
            self.get_parameter('motor_control_topic').value
        )
        self.arduino_command_topic = str(
            self.get_parameter('arduino_command_topic').value
        )
        self.steering_raw_topic = str(
            self.get_parameter('steering_raw_topic').value
        )
        self.command_rate_hz = max(
            1.0, float(self.get_parameter('command_rate_hz').value)
        )
        self.input_timeout = max(
            0.05, float(self.get_parameter('input_timeout_sec').value)
        )
        self.steering_feedback_timeout = max(
            0.05,
            float(
                self.get_parameter(
                    'steering_feedback_timeout_sec'
                ).value
            ),
        )
        self.max_drive_pwm = max(
            0, min(255, int(self.get_parameter('max_drive_pwm').value))
        )
        self.drive_accel_pwm_per_sec = max(
            0.0,
            float(self.get_parameter('drive_accel_pwm_per_sec').value),
        )
        self.drive_decel_pwm_per_sec = max(
            0.0,
            float(self.get_parameter('drive_decel_pwm_per_sec').value),
        )
        self.steer_pwm = max(
            0, min(255, abs(int(self.get_parameter('steer_pwm').value)))
        )
        self.steer_max_angle_deg = max(
            1.0, abs(float(self.get_parameter('steer_max_angle_deg').value))
        )
        self.steer_angle_tolerance_deg = max(
            0.0,
            float(self.get_parameter('steer_angle_tolerance_deg').value),
        )
        self.steer_raw_left = int(
            self.get_parameter('steer_raw_left').value
        )
        self.steer_raw_center = int(
            self.get_parameter('steer_raw_center').value
        )
        self.steer_raw_right = int(
            self.get_parameter('steer_raw_right').value
        )
        self.auto_center_on_start = bool(
            self.get_parameter('auto_center_on_start').value
        )
        self.center_calib_sec = max(
            0.0, float(self.get_parameter('center_calib_sec').value)
        )
        self.center_calib_timeout_sec = max(
            self.center_calib_sec,
            float(
                self.get_parameter('center_calib_timeout_sec').value
            ),
        )
        self.steer_left_offset_raw = max(
            1, abs(int(self.get_parameter('steer_left_offset_raw').value))
        )
        self.steer_right_offset_raw = max(
            1, abs(int(self.get_parameter('steer_right_offset_raw').value))
        )
        self.steer_raw_median_window = max(
            1, int(self.get_parameter('steer_raw_median_window').value)
        )
        self.steer_pid_kp = max(
            0.0, float(self.get_parameter('steer_pid_kp').value)
        )
        self.steer_pid_ki = max(
            0.0, float(self.get_parameter('steer_pid_ki').value)
        )
        self.steer_pid_kd = max(
            0.0, float(self.get_parameter('steer_pid_kd').value)
        )
        self.steer_pid_integral_limit_pwm = max(
            0.0,
            float(
                self.get_parameter(
                    'steer_pid_integral_limit_pwm'
                ).value
            ),
        )
        self.steer_pid_derivative_filter_alpha = max(
            0.0,
            min(
                1.0,
                float(
                    self.get_parameter(
                        'steer_pid_derivative_filter_alpha'
                    ).value
                ),
            ),
        )
        self.steer_min_pwm = max(
            0,
            min(
                self.steer_pwm,
                abs(int(self.get_parameter('steer_min_pwm').value)),
            ),
        )
        if not (
            self.steer_raw_left
            > self.steer_raw_center
            > self.steer_raw_right
        ):
            self.get_logger().warn(
                'Invalid steering raw calibration; using 530/455/380'
            )
            self.steer_raw_left = STEER_RAW_LEFT
            self.steer_raw_center = STEER_RAW_CENTER
            self.steer_raw_right = STEER_RAW_RIGHT
        self.last_input_time = None
        self.last_steering_feedback_time = None
        self.drive_pwm = 0
        self.current_drive_pwm = 0.0
        self.target_steer_angle_deg = 0.0
        self.steer_angle_deg = 0.0
        self.steer_raw_value = None
        self.steer_raw_samples = deque(
            maxlen=self.steer_raw_median_window
        )
        self.center_calibration_active = self.auto_center_on_start
        self.center_calibration_started_at = self.get_clock().now()
        self.center_calibration_first_feedback_at = None
        self.center_calibration_samples = []
        self.steer_angle_velocity_deg_per_sec = 0.0
        self.pid_integral_error = 0.0
        self.last_pid_update_time = None
        self.command_publisher = self.create_publisher(
            Int16MultiArray,
            self.arduino_command_topic,
            10,
        )
        self.create_subscription(
            Int16MultiArray,
            self.motor_control_topic,
            self.motor_control_callback,
            10,
        )
        self.create_subscription(
            Int16,
            self.steering_raw_topic,
            self.steering_feedback_callback,
            10,
        )
        self.create_timer(1.0 / self.command_rate_hz, self.timer_callback)
        self.get_logger().info(
            f'{self.motor_control_topic} target -> '
            f'{self.arduino_command_topic} PWM using '
            f'{self.steering_raw_topic} closed-loop feedback; '
            f'raw left/center/right='
            f'{self.steer_raw_left}/{self.steer_raw_center}/'
            f'{self.steer_raw_right}; PID profile={self.steer_pid_profile} gains='
            f'{self.steer_pid_kp:.2f}/{self.steer_pid_ki:.2f}/'
            f'{self.steer_pid_kd:.2f}; '
            f'drive ramp accel/decel='
            f'{self.drive_accel_pwm_per_sec:.1f}/'
            f'{self.drive_decel_pwm_per_sec:.1f} PWM/s; '
            f'auto center={self.auto_center_on_start}'
        )

    def motor_control_callback(self, msg):
        self.last_input_time = self.get_clock().now()
        steer = int(msg.data[0]) if len(msg.data) > 0 else 0
        speed = int(msg.data[1]) if len(msg.data) > 1 else 0
        # 목표 구동값만 갱신한다. 실제 출력 가·감속 램프는 timer_callback에서 처리.
        self.drive_pwm = self.limit_drive_pwm(speed)
        previous_error = (
            self.target_steer_angle_deg - self.steer_angle_deg
        )
        self.target_steer_angle_deg = self.clamp_steer_angle(steer)
        next_error = self.target_steer_angle_deg - self.steer_angle_deg
        if previous_error * next_error < 0.0:
            self.pid_integral_error = 0.0

    def steering_feedback_callback(self, msg):
        raw_value = int(msg.data)
        if not 0 <= raw_value <= 1023:
            return
        now = self.get_clock().now()
        if self.center_calibration_active:
            self.last_steering_feedback_time = now
            if self.center_calibration_first_feedback_at is None:
                self.center_calibration_first_feedback_at = now
            self.center_calibration_samples.append(raw_value)
            self.finish_center_calibration_if_ready(now)
            return

        self.steer_raw_samples.append(raw_value)
        filtered_raw_value = int(round(median(self.steer_raw_samples)))
        next_angle = self.raw_to_steer_angle(filtered_raw_value)
        if self.last_steering_feedback_time is not None:
            feedback_dt = (
                now - self.last_steering_feedback_time
            ).nanoseconds / 1e9
            if (
                feedback_dt > 0.0
                and feedback_dt
                <= self.steering_feedback_timeout * 2.0
            ):
                raw_velocity = (
                    next_angle - self.steer_angle_deg
                ) / feedback_dt
                alpha = self.steer_pid_derivative_filter_alpha
                self.steer_angle_velocity_deg_per_sec = (
                    alpha * raw_velocity
                    + (1.0 - alpha)
                    * self.steer_angle_velocity_deg_per_sec
                )
            else:
                self.steer_angle_velocity_deg_per_sec = 0.0
        else:
            self.steer_angle_velocity_deg_per_sec = 0.0
        self.steer_raw_value = filtered_raw_value
        self.steer_angle_deg = next_angle
        self.last_steering_feedback_time = now

    def timer_callback(self):
        now = self.get_clock().now()
        if self.center_calibration_active:
            self.finish_center_calibration_if_ready(now)
            self.current_drive_pwm = 0.0
            self.reset_pid_controller()
            steer_pwm, drive_pwm = 0, 0
        elif self.is_input_stale(now):
            self.reset_pid_controller()
            # [소프트 스타트] 컨트롤러 신호 끊김 = 비상 상황이므로 감속 없이 즉시 정지.
            self.current_drive_pwm = 0.0
            steer_pwm, drive_pwm = 0, 0
        elif self.is_steering_feedback_stale(now):
            self.reset_pid_controller()
            self.get_logger().warn(
                'Steering A1 feedback missing/stale; stopping vehicle',
                throttle_duration_sec=1.0,
            )
            # [소프트 스타트] 조향 피드백 끊김도 비상 상황이므로 즉시 정지.
            self.current_drive_pwm = 0.0
            steer_pwm, drive_pwm = 0, 0
        else:
            steer_pwm = self.calculate_steer_pwm(self.pid_dt(now))
            # [소프트 스타트] 목표 구동값으로 바로 보내지 않고 가·감속 램프를 거친 값을 전송.
            drive_pwm = self.ramp_drive_output(self.drive_pwm)
        self.publish_command(steer_pwm, drive_pwm)

    def ramp_drive_output(self, target):
        target = self.limit_drive_pwm(target)
        current = self.current_drive_pwm
        if hasattr(self, 'drive_accel_pwm_per_sec'):
            accel_rate = self.drive_accel_pwm_per_sec
            decel_rate = self.drive_decel_pwm_per_sec
        else:
            # Preserve compatibility with callers that construct the controller
            # directly using the former duration-based attributes.
            accel_rate = self.max_drive_pwm / self.drive_accel_duration_sec
            decel_rate = self.max_drive_pwm / self.drive_decel_duration_sec
        accel_step = accel_rate / self.command_rate_hz
        decel_step = decel_rate / self.command_rate_hz

        if current == 0:
            # 정지 상태에서 출발 → 목표 방향으로 accel_step 만큼 가속.
            if target > 0:
                current = min(target, accel_step)
            elif target < 0:
                current = max(target, -accel_step)
        elif (current > 0) == (target > 0) and target != 0:
            # 같은 방향(전진끼리 또는 후진끼리).
            if abs(target) >= abs(current):
                # 목표가 더 세다 → 가속(accel_step).
                if current > 0:
                    current = min(target, current + accel_step)
                else:
                    current = max(target, current - accel_step)
            else:
                # 목표가 더 약하다 → 감속(decel_step).
                if current > 0:
                    current = max(target, current - decel_step)
                else:
                    current = min(target, current + decel_step)
        else:
            # 목표가 0(정지)이거나 반대 방향(역전) → decel_step 으로 0까지 감속.
            # 0에 도달하면 다음 틱부터 위의 '정지에서 출발' 분기로 반대 방향 가속.
            if current > 0:
                current = max(0, current - decel_step)
            else:
                current = min(0, current + decel_step)

        # 부동소수점 누적 오차로 마지막 값이 139.999...처럼 남지 않게 끝점을 고정한다.
        if abs(current) < 1e-9:
            current = 0.0
        elif (
            target != 0
            and (current > 0) == (target > 0)
            and abs(target - current) < 1e-9
        ):
            current = float(target)

        self.current_drive_pwm = current
        return current

    def finish_center_calibration_if_ready(self, now):
        if not self.center_calibration_active:
            return

        if self.center_calibration_first_feedback_at is not None:
            sample_age = (
                now - self.center_calibration_first_feedback_at
            ).nanoseconds / 1e9
            if sample_age >= self.center_calib_sec:
                center = int(round(median(self.center_calibration_samples)))
                self.steer_raw_center = center
                self.steer_raw_left = center + self.steer_left_offset_raw
                self.steer_raw_right = center - self.steer_right_offset_raw
                self.complete_center_calibration(
                    f'center={self.steer_raw_center}, '
                    f'left/right={self.steer_raw_left}/'
                    f'{self.steer_raw_right}, '
                    f'samples={len(self.center_calibration_samples)}'
                )
                return

        total_age = (
            now - self.center_calibration_started_at
        ).nanoseconds / 1e9
        if (
            self.center_calibration_first_feedback_at is None
            and total_age >= self.center_calib_timeout_sec
        ):
            self.get_logger().warn(
                'No steering feedback during startup center calibration; '
                'using configured raw calibration'
            )
            self.complete_center_calibration('configured fallback')

    def complete_center_calibration(self, result):
        self.center_calibration_active = False
        self.center_calibration_samples.clear()
        self.steer_raw_samples.clear()
        self.steer_angle_deg = 0.0
        self.steer_angle_velocity_deg_per_sec = 0.0
        self.reset_pid_controller()
        self.get_logger().info(f'Steering center calibration complete: {result}')

    def pid_dt(self, now):
        nominal_dt = 1.0 / self.command_rate_hz
        if self.last_pid_update_time is None:
            dt = nominal_dt
        else:
            dt = (now - self.last_pid_update_time).nanoseconds / 1e9
            dt = max(0.001, min(dt, nominal_dt * 2.0))
        self.last_pid_update_time = now
        return dt

    def calculate_steer_pwm(self, dt=None):
        if dt is None:
            dt = 1.0 / self.command_rate_hz
        dt = max(0.001, float(dt))
        error = self.target_steer_angle_deg - self.steer_angle_deg
        if abs(error) <= self.steer_angle_tolerance_deg:
            self.pid_integral_error = 0.0
            return 0
        candidate_integral = self.pid_integral_error + error * dt
        if self.steer_pid_ki > 0.0:
            integral_limit = (
                self.steer_pid_integral_limit_pwm / self.steer_pid_ki
            )
            candidate_integral = max(
                -integral_limit,
                min(integral_limit, candidate_integral),
            )
        else:
            candidate_integral = 0.0
        proportional = self.steer_pid_kp * error
        derivative = (
            -self.steer_pid_kd
            * self.steer_angle_velocity_deg_per_sec
        )
        candidate_output = (
            proportional
            + self.steer_pid_ki * candidate_integral
            + derivative
        )
        # 출력 포화 방향으로 적분이 더 쌓이는 경우에는 이번 적분을 버린다.
        if (
            abs(candidate_output) > self.steer_pwm
            and candidate_output * error > 0.0
        ):
            output = (
                proportional
                + self.steer_pid_ki * self.pid_integral_error
                + derivative
            )
        else:
            self.pid_integral_error = candidate_integral
            output = candidate_output
        output = max(-self.steer_pwm, min(self.steer_pwm, output))
        if 0.0 < abs(output) < self.steer_min_pwm:
            output = self.steer_min_pwm if output > 0.0 else -self.steer_min_pwm
        return int(round(output))

    def reset_pid_controller(self):
        self.pid_integral_error = 0.0
        self.last_pid_update_time = None

    def raw_to_steer_angle(self, raw_value):
        raw_value = max(
            self.steer_raw_right,
            min(self.steer_raw_left, int(raw_value)),
        )
        if raw_value >= self.steer_raw_center:
            raw_span = self.steer_raw_left - self.steer_raw_center
            angle = -(
                (raw_value - self.steer_raw_center)
                * self.steer_max_angle_deg
                / raw_span
            )
        else:
            raw_span = self.steer_raw_center - self.steer_raw_right
            angle = (
                (self.steer_raw_center - raw_value)
                * self.steer_max_angle_deg
                / raw_span
            )
        return self.clamp_steer_angle(angle)

    def is_input_stale(self, now=None):
        if self.last_input_time is None:
            return True
        if now is None:
            now = self.get_clock().now()
        age = (now - self.last_input_time).nanoseconds / 1e9
        return age > self.input_timeout

    def is_steering_feedback_stale(self, now=None):
        if self.last_steering_feedback_time is None:
            return True
        if now is None:
            now = self.get_clock().now()
        age = (
            now - self.last_steering_feedback_time
        ).nanoseconds / 1e9
        return age > self.steering_feedback_timeout

    def publish_command(self, steer_pwm, drive_pwm):
        message = Int16MultiArray()
        message.data = [
            max(-255, min(255, int(steer_pwm))),
            self.limit_drive_pwm(drive_pwm),
        ]
        self.command_publisher.publish(message)

    def limit_drive_pwm(self, value):
        return max(-self.max_drive_pwm, min(self.max_drive_pwm, int(value)))

    def clamp_steer_angle(self, value):
        return max(
            -self.steer_max_angle_deg,
            min(self.steer_max_angle_deg, float(value)),
        )

    def destroy_node(self):
        try:
            self.publish_command(0, 0)
        except Exception:
            pass
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DriveControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
