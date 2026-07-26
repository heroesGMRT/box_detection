import os
from glob import glob
from setuptools import setup

package_name = 'red_box_detector'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='a',
    maintainer_email='you@example.com',
    description='Color/depth based red box detector for RealSense D435i (no training required)',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'red_box_detector_node = red_box_detector.red_box_detector_node:main',
        ],
    },
)
