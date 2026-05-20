from setuptools import find_packages, setup

package_name = 'ur_yt_motion'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='asus',
    maintainer_email='jeevaspam@gmail.com',
    description='Motion pipeline nodes for UR5 robot',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'pick_place        = ur_yt_motion.pick_place:main',
            'pick_place_vision = ur_yt_motion.pick_place_vision:main',
        ],
    },
)
