from setuptools import find_packages, setup

package_name = 'ur_yt_vision'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'google-genai'],
    zip_safe=True,
    maintainer='asus',
    maintainer_email='jeevaspam@gmail.com',
    description='Vision pipeline nodes for UR5 robot',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'object_position_server = ur_yt_vision.object_position_server:main',
            'object_position = ur_yt_vision.object_position:main',
            'color_detection = ur_yt_vision.color_detection:main',
            'llm_commander = ur_yt_vision.llm_commander:main',
        ],
    },
)
