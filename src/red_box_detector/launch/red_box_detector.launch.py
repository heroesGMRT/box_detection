from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os

# Inject workspace lib path to allow loading libdiagnostic_updater.so
workspace_lib = '/home/heroes/Workspace/Box_Detection_ws/lib'
if 'LD_LIBRARY_PATH' in os.environ:
    os.environ['LD_LIBRARY_PATH'] = workspace_lib + ':' + os.environ['LD_LIBRARY_PATH']
else:
    os.environ['LD_LIBRARY_PATH'] = workspace_lib



def generate_launch_description():
    realsense_launch_path = os.path.join(
        get_package_share_directory('realsense2_camera'),
        'launch',
        'rs_launch.py'
    )

    show_debug_window_arg = DeclareLaunchArgument(
        'show_debug_window',
        default_value='true',
        description='Whether to show the local cv2.imshow preview window'
    )

    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(realsense_launch_path),
        launch_arguments={
            'align_depth.enable': 'true',   # required so color/depth pixels line up
            'enable_color': 'true',
            'enable_depth': 'true',
            'pointcloud.enable': 'false',
        }.items()
    )

    detector_node = Node(
        package='red_box_detector',
        executable='red_box_detector_node',
        name='red_box_detector',
        output='screen',
        parameters=[{
            'debug': True,
            'show_debug_window': LaunchConfiguration('show_debug_window'),
            'min_area_px': 400,
            'forward_speed': 0.1,
            'target_distance': 0.18,
            'angular_gain': 0.5,
        }]
    )

    return LaunchDescription([
        show_debug_window_arg,
        realsense_launch,
        detector_node
    ])

