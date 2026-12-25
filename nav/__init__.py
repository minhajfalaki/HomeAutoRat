"""House-agnostic point-to-point navigation (SPEC_NAV Phase 3). numpy and the standard library only.

Everything about the house arrives as plain arrays (oriented boxes, passage doors), built outside this package by
sim/nav_bridge.py from the scene MJCF and model/articulations.yaml. The robot is reached only through a walk(vx, vy, wz)
callable. Nothing here names a room, a part or a coordinate of a particular house.
"""
