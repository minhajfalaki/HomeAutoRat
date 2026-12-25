"""Estimators (SPEC_PERCEPTION 4c-4e): visual odometry, leg odometry, IMU strapdown; later the filter and map matching.

Working rules this package keeps (tests/test_perception_no_truth.py checks the first two):
  - an estimator never reads the true pose: nothing here imports the simulator (sim/, robot/walker), the nav bridge, or
    reads /truth topics. Inputs are sensor samples (sensors.base.Sample, live from the rig or from sensors.replay), the
    robot's own geometry (its MJCF, as a real robot has its URDF) and a start pose given by the caller;
  - house-agnostic: no room names or coordinates of any flat.
"""
