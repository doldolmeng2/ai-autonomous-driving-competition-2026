from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """Viewer-only launch.

    Sensor drivers are owned by ``sensor_topic/sensors.launch.py``.  Starting
    them here too opens the same camera, serial, and LiDAR devices twice.
    """
    return LaunchDescription([
        # All nodes below only subscribe to already-published sensor topics.
        Node(package='sensor_utils', executable='camera_viewer_node', output='screen'),
        Node(package='sensor_utils', executable='lidar_viewer_node', output='screen'),
        Node(package='sensor_utils', executable='controller_viewer_node', output='screen'),
    ])
