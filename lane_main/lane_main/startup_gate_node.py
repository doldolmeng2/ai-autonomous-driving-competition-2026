"""Wait until required sensor streams and inference nodes are ready."""

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Bool


DEFAULT_SENSOR_TOPICS = [
    '/camera/low/image_raw',
    '/camera/high/image_raw',
    '/scan',
]
SENSOR_TYPES = {
    '/camera/low/image_raw': Image,
    '/camera/high/image_raw': Image,
    '/scan': LaserScan,
}


class StartupGateNode(Node):
    """Exit successfully after sensors and inference warm-ups are ready."""

    def __init__(self):
        super().__init__('lane_startup_gate')
        self.declare_parameter('sensor_topics', DEFAULT_SENSOR_TOPICS)
        # Humble은 빈 리스트의 배열 타입을 추론하지 못하므로 빈 문자열
        # sentinel로 STRING_ARRAY 타입을 고정하고 읽을 때 제거한다.
        self.declare_parameter('inference_ready_topics', [''])

        self.sensor_topics = list(
            self.get_parameter('sensor_topics')
            .get_parameter_value().string_array_value
        )
        self.inference_ready_topics = [
            topic for topic in (
                self.get_parameter('inference_ready_topics')
                .get_parameter_value().string_array_value
            )
            if topic
        ]
        unknown = set(self.sensor_topics) - set(SENSOR_TYPES)
        if unknown:
            raise ValueError(f'Unsupported sensor topics: {sorted(unknown)}')

        self.received_sensors = set()
        self.ready_inference = set()
        self.ready = False
        self._sensor_subscriptions = [
            self.create_subscription(
                SENSOR_TYPES[topic],
                topic,
                lambda _message, topic=topic: self._mark_sensor(topic),
                qos_profile_sensor_data,
            )
            for topic in self.sensor_topics
        ]
        ready_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._ready_subscriptions = [
            self.create_subscription(
                Bool,
                topic,
                lambda message, topic=topic: self._mark_inference(
                    topic, message
                ),
                ready_qos,
            )
            for topic in self.inference_ready_topics
        ]
        self.status_timer = self.create_timer(2.0, self._log_pending)
        self.get_logger().info(
            'Startup gate waiting for sensors: '
            + ', '.join(self.sensor_topics)
        )
        if self.inference_ready_topics:
            self.get_logger().info(
                'Startup gate waiting for inference warm-up: '
                + ', '.join(self.inference_ready_topics)
            )
        self._update_ready()

    def _mark_sensor(self, topic):
        if topic in self.received_sensors:
            return
        self.received_sensors.add(topic)
        self.get_logger().info(f'Sensor input confirmed: {topic}')
        self._update_ready()

    def _mark_inference(self, topic, message):
        if not message.data or topic in self.ready_inference:
            return
        self.ready_inference.add(topic)
        self.get_logger().info(f'Inference warm-up confirmed: {topic}')
        self._update_ready()

    def _update_ready(self):
        self.ready = (
            self.received_sensors == set(self.sensor_topics)
            and self.ready_inference == set(self.inference_ready_topics)
        )
        if self.ready:
            self.get_logger().info(
                'All sensor inputs and inference warm-ups are ready'
            )

    def _log_pending(self):
        pending_sensors = set(self.sensor_topics) - self.received_sensors
        pending_inference = (
            set(self.inference_ready_topics) - self.ready_inference
        )
        if pending_sensors:
            self.get_logger().info(
                'Waiting for sensor input: '
                + ', '.join(sorted(pending_sensors))
            )
        if pending_inference:
            self.get_logger().info(
                'Waiting for inference warm-up: '
                + ', '.join(sorted(pending_inference))
            )


def main(args=None):
    rclpy.init(args=args)
    node = StartupGateNode()
    interrupted = False
    try:
        while rclpy.ok() and not node.ready:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if interrupted:
        raise SystemExit(130)


if __name__ == '__main__':
    main()
