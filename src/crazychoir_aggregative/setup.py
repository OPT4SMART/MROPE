from setuptools import setup
from glob import glob


package_name = 'crazychoir_aggregative'

# Every script <folder>/<file>.py is installed as the executable
# crazychoir_<folder>_<file> (e.g. crazychoir_aggregative_collision).
scripts = {
    # Single obstacle-compression node: Monte Carlo campaigns and huge-forest scalability test
    'aggregative': [
        'closest_robot_getter', 'collision', 'controller', 'ellipse', 'ellipse_huge_forest',
        'gui', 'guidance', 'simple_guidance', 'trajectory', 'trajectory_ramp',
        # linear-constraint baseline (no ellipse compression)
        'no_ellipse_huge_forest', 'guidance_no_ell', 'collision_no_ell',
    ],
    # Real-world experiment (Vicon + Crazyradio)
    'aggregative_vicon': [
        'closest_robot_getter', 'collision', 'controller', 'controller_tb', 'ellipse_tb',
        'gui', 'guidance', 'radio', 'simple_guidance', 'trajectory', 'trajectory_ramp',
    ],
    # Centralized PSF baseline
    'centralized_filter': [
        'collision', 'controller', 'ellipse', 'guidance', 'simple_guidance', 'trajectory', 'trajectory_ramp',
    ],
    # Distributed ellipse consensus: virtual experiment and consensus Monte Carlo
    'distributed_ellipse': [
        'closest_robot_getter', 'collision', 'controller', 'controller_tb_virtual_experiment', 'ellipse',
        'guidance', 'guidance_target', 'guidance_tb', 'simple_guidance', 'trajectory', 'trajectory_ramp',
    ],
}

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name] + [f'{package_name}.{sub}' for sub in scripts],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name, glob('launch/*.launch.py')),
        ('share/' + package_name, glob('resource/*.urdf')),
        ('share/' + package_name + '/worlds', glob('worlds/*.wbt')),
        ('share/' + package_name + '/worlds/meshes', glob('worlds/meshes/*.stl')),
    ],
    install_requires=['setuptools', 'crazychoir'],
    zip_safe=True,
    maintainer='Alice Rosetti',
    maintainer_email='info@opt4smart.eu',
    description='MRoPE: multi-robot safe cooperative strategy via predictive safety filters and ellipse-based constraint compression (Crazyflie / ROS 2 / Webots).',
    license='GPL-3.0-only',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'crazychoir_{0}_{1} = crazychoir_aggregative.{0}.{1}:main'.format(package, file)
            for package, files in scripts.items() for file in files
        ],
    },
)
