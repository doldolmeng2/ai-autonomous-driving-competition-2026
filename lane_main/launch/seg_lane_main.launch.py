"""seg_lane_main.launch.py

timed_lane_main.launch.py 와 완전히 같은 구성인데, 차선 인식만 색 임계값
대신 세그멘테이션 모델을 쓴다(lane_offset/seg_lane_offset_node).

lane_main / drive_control 은 그대로다. 인식 방식만 바뀐다.

사용:
    ros2 launch lane_main seg_lane_main.launch.py

    # 다른 모델로
    ros2 launch lane_main seg_lane_main.launch.py \
        model_path:=/path/to/best.pt dataset_info:=/path/to/dataset_info.json

    # 디버그 화면 켜기
    ros2 launch lane_main seg_lane_main.launch.py debug_view:=true

    # 모델을 안 쓰고 색 임계값으로 (기존 노드와 같은 동작이 되는지 확인용)
    ros2 launch lane_main seg_lane_main.launch.py model_path:=none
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

    # 빈 문자열이면 노드가 자기 기본 경로(lane_seg/models/)를 쓴다.
    arguments = [
        DeclareLaunchArgument(
            'model_path', default_value='',
            description='학습된 .pt 경로. 비우면 lane_seg/models/lane_pidnet_s.pt',
        ),
        DeclareLaunchArgument(
            'dataset_info', default_value='',
            description='모델과 짝인 dataset_info.json. 비우면 lane_seg/models/ 아래',
        ),
        DeclareLaunchArgument(
            'lane_seg_root', default_value='',
            description='lane_seg 폴더 경로. 비우면 저장소 안에서 찾는다',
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
        DeclareLaunchArgument(
            'fallback_to_color', default_value='true',
            description='추론 실패 시 기존 색 임계값으로 자동 전환',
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
            # 상속 때문에 기본 노드 이름이 timed_lane_offset_node_ngg 라서
            # 기존 노드와 겹친다. 여기서 바꿔 준다.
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
                'fallback_to_color': LaunchConfiguration('fallback_to_color'),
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
