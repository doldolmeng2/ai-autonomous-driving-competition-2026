"""YOLOv8 ONNX traffic-light detector for the mission lane pipeline."""

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Int16MultiArray


IMAGE_TOPIC = '/camera/low/image_raw'
TRAFFIC_LIGHT_STATE_TOPIC = '/traffic_light_state'
TRAFFIC_LIGHT_READY_TOPIC = '/traffic_light_yolo/ready'

STATE_RED_LIGHT = 0
STATE_GREEN_LIGHT = 1
STATE_NO_LIGHT = 2

CONFIDENCE_THRESHOLD = 0.9
MIN_BBOX_WIDTH_PX = 100
MIN_BBOX_HEIGHT_PX = 50
FRAME_INTERVAL = 1
INPUT_SIZE = 640
RED_CLASS_ID = 2
GREEN_CLASS_ID = 0
NO_LIGHT_CLASS_ID = 1
CUDA_DEVICE_ID = 0
DEBUG_VIEW = False
DEBUG_WINDOW_NAME = 'traffic_light_yolo_bbox'


class TrafficLightYoloNode(Node):
    """Run YOLO, publish its state, and optionally draw the selected bbox."""

    def __init__(self):
        super().__init__('traffic_light_yolo_node')

        self.declare_parameter('image_topic', IMAGE_TOPIC)
        self.declare_parameter('state_topic', TRAFFIC_LIGHT_STATE_TOPIC)
        self.declare_parameter('model_path', '')
        self.declare_parameter('confidence_threshold', CONFIDENCE_THRESHOLD)
        self.declare_parameter('min_bbox_width_px', MIN_BBOX_WIDTH_PX)
        self.declare_parameter('min_bbox_height_px', MIN_BBOX_HEIGHT_PX)
        self.declare_parameter('frame_interval', FRAME_INTERVAL)
        self.declare_parameter('input_size', INPUT_SIZE)
        self.declare_parameter('cuda_device_id', CUDA_DEVICE_ID)
        self.declare_parameter('red_class_id', RED_CLASS_ID)
        self.declare_parameter('green_class_id', GREEN_CLASS_ID)
        self.declare_parameter('no_light_class_id', NO_LIGHT_CLASS_ID)
        self.declare_parameter('debug_view', DEBUG_VIEW)
        self.declare_parameter('debug_window_name', DEBUG_WINDOW_NAME)

        self.image_topic = str(self.get_parameter('image_topic').value)
        self.state_topic = str(self.get_parameter('state_topic').value)
        self.model_path = Path(str(self.get_parameter('model_path').value))
        self.confidence_threshold = float(np.clip(
            self.get_parameter('confidence_threshold').value, 0.0, 1.0
        ))
        self.min_bbox_width_px = max(
            0, int(self.get_parameter('min_bbox_width_px').value)
        )
        self.min_bbox_height_px = max(
            0, int(self.get_parameter('min_bbox_height_px').value)
        )
        self.frame_interval = max(
            1, int(self.get_parameter('frame_interval').value)
        )
        self.input_size = max(32, int(self.get_parameter('input_size').value))
        self.cuda_device_id = max(
            0, int(self.get_parameter('cuda_device_id').value)
        )
        self.red_class_id = int(self.get_parameter('red_class_id').value)
        self.green_class_id = int(self.get_parameter('green_class_id').value)
        self.no_light_class_id = int(
            self.get_parameter('no_light_class_id').value
        )
        self.debug_view = bool(self.get_parameter('debug_view').value)
        self.debug_window_name = str(
            self.get_parameter('debug_window_name').value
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
        self._setup_cuda_session()

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.state_pub = self.create_publisher(
            Int16MultiArray, self.state_topic, 10
        )
        ready_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.ready_pub = self.create_publisher(
            Bool, TRAFFIC_LIGHT_READY_TOPIC, ready_qos
        )
        self.create_subscription(Image, self.image_topic, self.image_callback, qos)
        self.frame_count = 0
        self.last_state = None
        ready = Bool()
        ready.data = True
        self.ready_pub.publish(ready)

        self.get_logger().info(
            f'YOLO traffic light ready: model={self.model_path}, '
            f'image={self.image_topic}, state={self.state_topic}, '
            f'every={self.frame_interval} frames, input={self.input_size}x'
            f'{self.input_size}, provider=CUDAExecutionProvider:'
            f'{self.cuda_device_id}, confidence>={self.confidence_threshold:.2f}'
            f', bbox>{self.min_bbox_width_px}x{self.min_bbox_height_px}px'
        )

    def _setup_cuda_session(self):
        """Load the ONNX model with CUDA 12/cuDNN libraries from PyTorch."""
        if not torch.cuda.is_available():
            raise RuntimeError(
                'PyTorch CUDA is unavailable; refusing to start YOLO on CPU'
            )
        if self.cuda_device_id >= torch.cuda.device_count():
            raise RuntimeError(
                f'CUDA device {self.cuda_device_id} is unavailable; '
                f'device_count={torch.cuda.device_count()}'
            )

        # 이 프로세스에서도 PyTorch의 CUDA 12/cuDNN 9 라이브러리를 먼저
        # 로드한다. 시스템 CUDA 11.8보다 pip의 PyTorch 라이브러리를 우선한다.
        try:
            ort.preload_dlls(directory='')
            session_options = ort.SessionOptions()
            session_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=session_options,
                providers=[
                    (
                        'CUDAExecutionProvider',
                        {'device_id': self.cuda_device_id},
                    ),
                    # CUDA가 지원하지 않는 일부 shape/memory 연산만 CPU에서
                    # 처리할 수 있게 두되, 주 Provider는 아래에서 CUDA로 강제한다.
                    'CPUExecutionProvider',
                ],
            )
        except Exception as error:
            raise RuntimeError(
                f'Failed to load traffic-light ONNX model with CUDA: '
                f'{self.model_path}: {error}'
            ) from error

        providers = self.session.get_providers()
        if not providers or providers[0] != 'CUDAExecutionProvider':
            raise RuntimeError(
                f'CUDAExecutionProvider is not active: {providers}; '
                'refusing silent CPU fallback'
            )

        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise RuntimeError(
                f'Expected one YOLO input, got {len(inputs)}'
            )
        model_input = inputs[0]
        if model_input.type != 'tensor(float)':
            raise RuntimeError(
                f'Expected float32 YOLO input, got {model_input.type}'
            )
        if len(model_input.shape) != 4:
            raise RuntimeError(
                f'Expected NCHW YOLO input, got {model_input.shape}'
            )
        fixed_height = model_input.shape[2]
        fixed_width = model_input.shape[3]
        if (
            isinstance(fixed_height, int)
            and isinstance(fixed_width, int)
            and (fixed_height, fixed_width)
            != (self.input_size, self.input_size)
        ):
            raise RuntimeError(
                f'Configured input {self.input_size}x{self.input_size} does not '
                f'match ONNX input {fixed_width}x{fixed_height}'
            )
        self.input_name = model_input.name
        self.output_names = [output.name for output in self.session.get_outputs()]

        dummy = np.zeros(
            (1, 3, self.input_size, self.input_size), dtype=np.float32
        )
        warmup_started = time.monotonic()
        try:
            self.session.run(self.output_names, {self.input_name: dummy})
        except Exception as error:
            raise RuntimeError(
                f'YOLO CUDA warm-up failed: {error}'
            ) from error
        self.get_logger().info(
            f'ONNX Runtime CUDA ready: ORT={ort.__version__}, '
            f'torch={torch.__version__}, torch_cuda={torch.version.cuda}, '
            f'GPU={torch.cuda.get_device_name(self.cuda_device_id)}, '
            f'providers={providers}, warm-up='
            f'{time.monotonic() - warmup_started:.3f}s'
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
            state, confidence, bbox = self.infer_state(frame)
        except Exception as error:
            self.get_logger().error(
                f'Traffic-light inference failed: {error}',
                throttle_duration_sec=2.0,
            )
            state, confidence, bbox = STATE_NO_LIGHT, 0.0, (0, 0, 0, 0)
        bbox_size = self.bbox_size(bbox)
        if (
            bbox_size[0] <= self.min_bbox_width_px
            or bbox_size[1] <= self.min_bbox_height_px
        ):
            state, confidence, bbox = (
                STATE_NO_LIGHT,
                0.0,
                (0, 0, 0, 0),
            )
            bbox_size = (0, 0)
        self.publish_state(state, confidence, bbox_size)
        if self.debug_view:
            self.show_debug(frame, state, confidence, bbox)

    def infer_state(self, frame):
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )
        outputs = self.session.run(
            self.output_names, {self.input_name: blob}
        )
        if not outputs:
            return STATE_NO_LIGHT, 0.0, (0, 0, 0, 0)
        output = outputs[0]
        predictions = self.normalize_predictions(output)
        if predictions.size == 0:
            return STATE_NO_LIGHT, 0.0, (0, 0, 0, 0)

        # 일부 end-to-end ONNX export는 [x1, y1, x2, y2, score, class_id]를 낸다.
        if predictions.shape[1] == 6:
            confidences = predictions[:, 4]
            class_ids = np.rint(predictions[:, 5]).astype(np.int32)
            state, confidence, index = self.select_detection(
                class_ids, confidences
            )
            bbox = self.bbox_in_frame(
                predictions[index, :4] if index is not None else None,
                frame.shape,
                xyxy=True,
            )
            return state, confidence, bbox

        score_start = 4
        score_end = score_start + self.class_count
        if predictions.shape[1] < score_end:
            raise ValueError(
                f'Unexpected YOLO output shape: {tuple(predictions.shape)}'
            )
        class_scores = predictions[:, score_start:score_end]
        class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]
        state, confidence, index = self.select_detection(class_ids, confidences)
        bbox = self.bbox_in_frame(
            predictions[index, :4] if index is not None else None,
            frame.shape,
            xyxy=False,
        )
        return state, confidence, bbox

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

    def select_detection(self, class_ids, confidences):
        # 빨강과 초록이 동시에 임계값을 넘으면 안전을 위해 빨강을 우선한다.
        for class_id, state in (
            (self.red_class_id, STATE_RED_LIGHT),
            (self.green_class_id, STATE_GREEN_LIGHT),
            (self.no_light_class_id, STATE_NO_LIGHT),
        ):
            indices = np.flatnonzero(
                (class_ids == class_id)
                & (confidences >= self.confidence_threshold)
            )
            if indices.size:
                best_index = int(indices[np.argmax(confidences[indices])])
                return state, float(confidences[best_index]), best_index
        # 모든 클래스가 임계값 미만이면 no_light와 빈 bbox를 보낸다.
        return STATE_NO_LIGHT, 0.0, None

    def state_from_detections(self, class_ids, confidences):
        """Return the legacy state/confidence pair for callers and tests."""
        state, confidence, _index = self.select_detection(
            class_ids, confidences
        )
        return state, confidence

    def bbox_in_frame(self, box, frame_shape, *, xyxy):
        """Convert a selected model-space box to source-frame ``xyxy``."""
        if box is None:
            return 0, 0, 0, 0

        box = np.asarray(box, dtype=np.float32)
        if xyxy:
            model_x1, model_y1, model_x2, model_y2 = map(float, box[:4])
        else:
            center_x, center_y, model_width, model_height = map(
                float, box[:4]
            )
            model_x1 = center_x - model_width / 2.0
            model_y1 = center_y - model_height / 2.0
            model_x2 = center_x + model_width / 2.0
            model_y2 = center_y + model_height / 2.0

        # 일반 YOLO export는 input_size 픽셀 좌표를 사용한다. 일부 export가
        # 0~1 정규화 좌표를 내는 경우도 함께 처리한다.
        normalized = bool(np.max(np.abs(box)) <= 2.0)
        source_extent = 1.0 if normalized else float(self.input_size)
        frame_height, frame_width = frame_shape[:2]
        x1 = int(round(model_x1 * frame_width / source_extent))
        y1 = int(round(model_y1 * frame_height / source_extent))
        x2 = int(round(model_x2 * frame_width / source_extent))
        y2 = int(round(model_y2 * frame_height / source_extent))
        return (
            int(np.clip(min(x1, x2), 0, frame_width)),
            int(np.clip(min(y1, y2), 0, frame_height)),
            int(np.clip(max(x1, x2), 0, frame_width)),
            int(np.clip(max(y1, y2), 0, frame_height)),
        )

    @staticmethod
    def bbox_size(bbox):
        x1, y1, x2, y2 = bbox
        return max(0, x2 - x1), max(0, y2 - y1)

    def bbox_size_in_frame(self, box, frame_shape, *, xyxy):
        """Compatibility helper returning only source-frame bbox size."""
        return self.bbox_size(
            self.bbox_in_frame(box, frame_shape, xyxy=xyxy)
        )

    def show_debug(self, frame, state, confidence, bbox):
        debug = frame.copy()
        # 추론 선택 단계와 동일한 임계값을 시각화에도 한 번 더 적용한다.
        # 임계값 미만 결과에는 클래스명이나 bbox를 표시하지 않는다.
        if confidence < self.confidence_threshold:
            cv2.putText(
                debug,
                f'no detection: conf>={self.confidence_threshold:.2f}, '
                f'bbox>{self.min_bbox_width_px}x{self.min_bbox_height_px}px',
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (180, 180, 180),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(self.debug_window_name, debug)
            cv2.waitKey(1)
            return

        labels = {
            STATE_RED_LIGHT: ('red_light', (0, 0, 255)),
            STATE_GREEN_LIGHT: ('green_light', (0, 255, 0)),
            STATE_NO_LIGHT: ('no_light', (180, 180, 180)),
        }
        label, color = labels.get(state, ('unknown', (0, 165, 255)))
        x1, y1, x2, y2 = bbox
        bbox_width, bbox_height = self.bbox_size(bbox)
        if bbox_width > 0 and bbox_height > 0:
            draw_x2 = min(x2, debug.shape[1] - 1)
            draw_y2 = min(y2, debug.shape[0] - 1)
            cv2.rectangle(debug, (x1, y1), (draw_x2, draw_y2), color, 2)
            text_y = max(22, y1 - 8)
            cv2.putText(
                debug,
                f'{label} {confidence:.2f} {bbox_width}x{bbox_height}px',
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                debug,
                f'{label} {confidence:.2f} bbox=none',
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
        cv2.imshow(self.debug_window_name, debug)
        cv2.waitKey(1)

    def publish_state(self, state, confidence=0.0, bbox_size=(0, 0)):
        bbox_width, bbox_height = bbox_size
        msg = Int16MultiArray()
        msg.data = [int(state), int(bbox_width), int(bbox_height)]
        self.state_pub.publish(msg)
        if state != self.last_state:
            label = {
                STATE_RED_LIGHT: 'red_light',
                STATE_GREEN_LIGHT: 'green_light',
                STATE_NO_LIGHT: 'no_light',
            }[state]
            self.get_logger().info(
                f'Traffic light: {label} state={state} '
                f'confidence={confidence:.3f} '
                f'bbox={bbox_width}x{bbox_height}px'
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

    def destroy_node(self):
        if self.debug_view:
            cv2.destroyAllWindows()
        return super().destroy_node()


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
