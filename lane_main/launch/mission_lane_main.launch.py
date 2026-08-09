"""PIDNet-based mission lane driving launch.

PIDNet 세그멘테이션 모델로 차선을 인식한다.
차선 변경은 lane_offset/mission_lane_offset_node가 담당한다.

사용:
    ros2 launch lane_main mission_lane_main.launch.py

    # 다른 모델로 실행
    ros2 launch lane_main mission_lane_main.launch.py \
        model_path:=/path/to/best.pt dataset_info:=/path/to/dataset_info.json

    # 디버그 화면 켜기(기본값은 꺼짐)
    ros2 launch lane_main mission_lane_main.launch.py debug_view:=true
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    LogInfo,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


PROJECT_ROOT = Path(
    '/home/hailab/osy/260801/ai-autonomous-driving-competition-2026'
)
LANE_SEG_ROOT = PROJECT_ROOT / 'lane_seg'
DEFAULT_MODEL_PATH = LANE_SEG_ROOT / 'models' / 'lane_pidnet_s.pt'
DEFAULT_DATASET_INFO = LANE_SEG_ROOT / 'models' / 'dataset_info.json'
TRAFFIC_LIGHT_MODEL_CANDIDATES = (
    PROJECT_ROOT / 'lane_main' / 'models' / 'traffic_light.onnx',
    PROJECT_ROOT / 'lane_main' / 'lane_main' / 'traffic_light.onnx',
)
DEFAULT_TRAFFIC_LIGHT_MODEL_PATH = next(
    (path for path in TRAFFIC_LIGHT_MODEL_CANDIDATES if path.is_file()),
    TRAFFIC_LIGHT_MODEL_CANDIDATES[0],
)


def start_after_readiness(actions):
    def handle_exit(event, _context):
        if event.returncode == 0:
            return [LogInfo(msg='Sensors ready; starting mission lane nodes'), *actions]
        return [
            LogInfo(msg='ERROR: Sensor readiness check failed; mission will not start'),
            EmitEvent(event=Shutdown(reason='Sensor readiness check failed')),
        ]

    return handle_exit


def generate_launch_description():
    sensor_topic_share = Path(get_package_share_directory('sensor_topic'))

    arguments = [
        DeclareLaunchArgument(
            'model_path', default_value=str(DEFAULT_MODEL_PATH),
            description='PIDNet 학습 가중치 경로',
        ),
        DeclareLaunchArgument(
            'dataset_info', default_value=str(DEFAULT_DATASET_INFO),
            description='PIDNet 클래스 정의 경로',
        ),
        DeclareLaunchArgument(
            'lane_seg_root', default_value=str(LANE_SEG_ROOT),
            description='lane_seg 패키지 루트 경로',
        ),
        DeclareLaunchArgument(
            'traffic_light_model_path',
            default_value=str(DEFAULT_TRAFFIC_LIGHT_MODEL_PATH),
            description='YOLOv8 신호등 ONNX 모델 경로',
        ),
        DeclareLaunchArgument(
            'traffic_light_confidence',
            default_value='0.7',
            description='신호등 클래스 최소 신뢰도',
        ),
        DeclareLaunchArgument(
            'traffic_light_frame_interval',
            default_value='1',
            description='신호등 추론 및 상태 발행 프레임 간격',
        ),
        DeclareLaunchArgument(
            'traffic_light_input_size', default_value='640',
            description='고정 YOLO ONNX 입력 한 변의 픽셀 수',
        ),
        DeclareLaunchArgument(
            'traffic_light_cuda_device_id', default_value='0',
            description='YOLO ONNX Runtime CUDA 장치 번호',
        ),
        DeclareLaunchArgument(
            'traffic_light_red_class_id', default_value='0',
            description='YOLO red_light class ID',
        ),
        DeclareLaunchArgument(
            'traffic_light_green_class_id', default_value='1',
            description='YOLO green_light class ID',
        ),
        DeclareLaunchArgument(
            'traffic_light_no_light_class_id', default_value='2',
            description='YOLO no_light class ID',
        ),
        DeclareLaunchArgument('device', default_value='cuda'),
        DeclareLaunchArgument(
            'pipeline_rate_hz', default_value='30.0',
            description='Camera, segmentation, control, and Arduino command rate',
        ),
        DeclareLaunchArgument(
            'lidar_rate_hz', default_value='10.0',
            description='LiDAR scan rate; fixed default is 10 Hz',
        ),
        DeclareLaunchArgument(
            'debug_view', default_value='false',
            description=(
                '메인 노드 및 PIDNet 추론 결과 OpenCV 디버그 창 표시'
            ),
        ),
    ]

    readiness = Node(
        package='sensor_topic',
        executable='sensor_readiness_node',
        output='screen',
        parameters=[{
            'required_topics': [
                '/scan',
                '/camera/high/image_raw',
                '/camera/low/image_raw',
            ],
        }],
    )

    application_actions = [
        Node(
            package='lane_main',
            executable='traffic_light_yolo_node',
            name='traffic_light_yolo_node',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('traffic_light_model_path'),
                'confidence_threshold': ParameterValue(
                    LaunchConfiguration('traffic_light_confidence'),
                    value_type=float,
                ),
                'frame_interval': ParameterValue(
                    LaunchConfiguration('traffic_light_frame_interval'),
                    value_type=int,
                ),
                'input_size': ParameterValue(
                    LaunchConfiguration('traffic_light_input_size'),
                    value_type=int,
                ),
                'cuda_device_id': ParameterValue(
                    LaunchConfiguration('traffic_light_cuda_device_id'),
                    value_type=int,
                ),
                'red_class_id': ParameterValue(
                    LaunchConfiguration('traffic_light_red_class_id'),
                    value_type=int,
                ),
                'green_class_id': ParameterValue(
                    LaunchConfiguration('traffic_light_green_class_id'),
                    value_type=int,
                ),
                'no_light_class_id': ParameterValue(
                    LaunchConfiguration('traffic_light_no_light_class_id'),
                    value_type=int,
                ),
            }],
        ),
        Node(
            package='lane_offset',
            executable='mission_lane_offset_node',
            name='mission_lane_offset_node',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('model_path'),
                'dataset_info': LaunchConfiguration('dataset_info'),
                'lane_seg_root': LaunchConfiguration('lane_seg_root'),
                'device': LaunchConfiguration('device'),
                'debug_view': LaunchConfiguration('debug_view'),
            }],
        ),
        Node(
            package='lane_main',
            executable='mission_lane_main_node',
            output='screen',
            parameters=[{
                'debug_view': LaunchConfiguration('debug_view'),
            }],
        ),
        Node(
            package='drive_control',
            executable='drive_control_node',
            output='screen',
            parameters=[{
                'steer_pid_profile': 'mission',
                'command_rate_hz': ParameterValue(
                    LaunchConfiguration('pipeline_rate_hz'), value_type=float
                ),
            }],
        ),
    ]

    return LaunchDescription([
        *arguments,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(sensor_topic_share / 'launch' / 'sensors.launch.py')
            ),
            launch_arguments={
                'camera_rate_hz': LaunchConfiguration('pipeline_rate_hz'),
                'arduino_command_rate_hz': LaunchConfiguration(
                    'pipeline_rate_hz'
                ),
                'lidar_rate_hz': LaunchConfiguration('lidar_rate_hz'),
            }.items(),
        ),
        RegisterEventHandler(OnProcessExit(
            target_action=readiness,
            on_exit=start_after_readiness(application_actions),
        )),
        readiness,
    ])
