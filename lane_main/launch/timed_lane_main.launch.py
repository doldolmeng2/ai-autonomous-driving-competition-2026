"""PIDNet-based timed lane driving launch.

PIDNet 세그멘테이션 모델로 차선을 인식한다(lane_offset/seg_lane_offset_node).

lane_main / drive_control 은 그대로다. 인식 방식만 바뀐다.

사용:
    ros2 launch lane_main timed_lane_main.launch.py

    # 다른 모델로
    ros2 launch lane_main timed_lane_main.launch.py \
        model_path:=/path/to/best.pt dataset_info:=/path/to/dataset_info.json

    # 디버그 화면 켜기
    ros2 launch lane_main timed_lane_main.launch.py debug_view:=true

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


def start_after_readiness(actions):
    def handle_exit(event, _context):
        if event.returncode == 0:
            return [LogInfo(msg='Sensors ready; starting seg lane nodes'), *actions]
        return [
            LogInfo(msg='ERROR: Sensor readiness check failed; seg lane will not start'),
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
            description='OpenCV 디버그 창. 주행 중에는 끄는 게 좋다',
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
            ],
        }],
    )

    application_actions = [
        Node(
            package='lane_offset',
            executable='seg_lane_offset_node',
            name='seg_lane_offset_node',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('model_path'),
                'dataset_info': LaunchConfiguration('dataset_info'),
                'lane_seg_root': LaunchConfiguration('lane_seg_root'),
                'device': LaunchConfiguration('device'),
                'processing_rate_hz': ParameterValue(
                    LaunchConfiguration('pipeline_rate_hz'), value_type=float
                ),
                'debug_view': LaunchConfiguration('debug_view'),
            }],
        ),
        Node(
            package='lane_main',
            executable='timed_lane_main_node',
            output='screen',
        ),
        Node(
            package='drive_control',
            executable='drive_control_node',
            output='screen',
            parameters=[{
                'steer_pid_profile': 'timed',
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
