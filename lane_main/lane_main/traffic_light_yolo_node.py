"""YOLOv8 ONNX traffic-light detector for the mission lane pipeline."""

from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Int16


IMAGE_TOPIC = '/camera/low/image_raw'
TRAFFIC_LIGHT_STATE_TOPIC = '/traffic_light_state'

STATE_RED_LIGHT = 0
STATE_GREEN_LIGHT = 1
STATE_NO_LIGHT = 2

CONFIDENCE_THRESHOLD = 0.7
FRAME_INTERVAL = 5
INPUT_SIZE = 640
RED_CLASS_ID = 0
GREEN_CLASS_ID = 1
NO_LIGHT_CLASS_ID = 2


class TrafficLightYoloNode(Node):
    """Run a YOLOv8 ONNX model every N frames and publish light state."""

    def __init__(self):
        super().__init__('traffic_light_yolo_node')

        self.declare_parameter('image_topic', IMAGE_TOPIC)
        self.declare_parameter('state_topic', TRAFFIC_LIGHT_STATE_TOPIC)
        self.declare_parameter('model_path', '')
        self.declare_parameter('confidence_threshold', CONFIDENCE_THRESHOLD)
        self.declare_parameter('frame_interval', FRAME_INTERVAL)
        self.declare_parameter('input_size', INPUT_SIZE)
        self.declare_parameter('red_class_id', RED_CLASS_ID)
        self.declare_parameter('green_class_id', GREEN_CLASS_ID)
        self.declare_parameter('no_light_class_id', NO_LIGHT_CLASS_ID)

        self.image_topic = str(self.get_parameter('image_topic').value)
        self.state_topic = str(self.get_parameter('state_topic').value)
        self.model_path = Path(str(self.get_parameter('model_path').value))
        self.confidence_threshold = float(np.clip(
            self.get_parameter('confidence_threshold').value, 0.0, 1.0
        ))
        self.frame_interval = max(
            1, int(self.get_parameter('frame_interval').value)
        )
        self.input_size = max(32, int(self.get_parameter('input_size').value))
        self.red_class_id = int(self.get_parameter('red_class_id').value)
        self.green_class_id = int(self.get_parameter('green_class_id').value)
        self.no_light_class_id = int(
            self.get_parameter('no_light_class_id').value
        )
        self.class_count = max(
            self.red_class_id,
            self.green_class_id,
            self.no_light_class_id,
        ) + 1

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f'YOLOv8 traffic-light ONNX model not found: {self.model_path}'
            )
        try:
            self.net = cv2.dnn.readNetFromONNX(str(self.model_path))
        except cv2.error as error:
            raise RuntimeError(
                f'Failed to load traffic-light ONNX model: {self.model_path}'
            ) from error

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.state_pub = self.create_publisher(Int16, self.state_topic, 10)
        self.create_subscription(Image, self.image_topic, self.image_callback, qos)
        self.frame_count = 0
        self.last_state = None

        self.get_logger().info(
            f'YOLO traffic light ready: model={self.model_path}, '
            f'image={self.image_topic}, state={self.state_topic}, '
            f'every={self.frame_interval} frames, '
            f'confidence>={self.confidence_threshold:.2f}'
        )

    def image_callback(self, msg):
        self.frame_count += 1
        if self.frame_count % self.frame_interval != 0:
            return

        frame = self.to_bgr(msg)
        if frame is None:
            self.publish_state(STATE_NO_LIGHT)
            return

        try:
            state, confidence = self.infer_state(frame)
        except (cv2.error, ValueError) as error:
            self.get_logger().error(
                f'Traffic-light inference failed: {error}',
                throttle_duration_sec=2.0,
            )
            state, confidence = STATE_NO_LIGHT, 0.0
        self.publish_state(state, confidence)

    def infer_state(self, frame):
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        output = self.net.forward()
        if isinstance(output, (list, tuple)):
            if not output:
                return STATE_NO_LIGHT, 0.0
            output = output[0]
        predictions = self.normalize_predictions(output)
        if predictions.size == 0:
            return STATE_NO_LIGHT, 0.0

        # 일부 end-to-end ONNX export는 [x1, y1, x2, y2, score, class_id]를 낸다.
        if predictions.shape[1] == 6:
            confidences = predictions[:, 4]
            class_ids = np.rint(predictions[:, 5]).astype(np.int32)
            return self.state_from_detections(class_ids, confidences)

        score_start = 4
        score_end = score_start + self.class_count
        if predictions.shape[1] < score_end:
            raise ValueError(
                f'Unexpected YOLO output shape: {tuple(predictions.shape)}'
            )
        class_scores = predictions[:, score_start:score_end]
        class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]
        return self.state_from_detections(class_ids, confidences)

    def normalize_predictions(self, output):
        predictions = np.asarray(output, dtype=np.float32)
        predictions = np.squeeze(predictions)
        if predictions.ndim == 1:
            predictions = predictions.reshape(1, -1)
        if predictions.ndim != 2:
            raise ValueError(f'Unexpected YOLO output shape: {output.shape}')

        expected_columns = 4 + self.class_count
        if (
            predictions.shape[0] in (6, expected_columns)
            and predictions.shape[1] > predictions.shape[0]
        ):
            predictions = predictions.T
        return predictions

    def state_from_detections(self, class_ids, confidences):
        red_confidence = self.max_class_confidence(
            class_ids, confidences, self.red_class_id
        )
        green_confidence = self.max_class_confidence(
            class_ids, confidences, self.green_class_id
        )

        # 빨강과 초록이 동시에 임계값을 넘으면 안전을 위해 빨강을 우선한다.
        if red_confidence >= self.confidence_threshold:
            return STATE_RED_LIGHT, red_confidence
        if green_confidence >= self.confidence_threshold:
            return STATE_GREEN_LIGHT, green_confidence
        # no_light 검출 또는 모든 클래스가 임계값 미만이면 모두 2이다.
        return STATE_NO_LIGHT, 0.0

    @staticmethod
    def max_class_confidence(class_ids, confidences, class_id):
        selected = confidences[class_ids == class_id]
        return float(np.max(selected)) if selected.size else 0.0

    def publish_state(self, state, confidence=0.0):
        msg = Int16()
        msg.data = int(state)
        self.state_pub.publish(msg)
        if state != self.last_state:
            label = {
                STATE_RED_LIGHT: 'red_light',
                STATE_GREEN_LIGHT: 'green_light',
                STATE_NO_LIGHT: 'no_light',
            }[state]
            self.get_logger().info(
                f'Traffic light: {label} state={state} confidence={confidence:.3f}'
            )
            self.last_state = state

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
                f'Invalid camera image buffer: {error}',
                throttle_duration_sec=5.0,
            )
            return None

        self.get_logger().warn(
            f'Unsupported camera encoding: {msg.encoding}',
            throttle_duration_sec=5.0,
        )
        return None


def main(args=None):
    rclpy.init(args=args)
    node = TrafficLightYoloNode()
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
