"""Minimal ROS API spies for preliminary publisher tests; no executor, DDS or real ROS traffic."""

from copy import deepcopy
import logging
import sys
from types import ModuleType, SimpleNamespace

from aimbot import clock


class String:
    def __init__(self):
        self.data = ""


class Time:
    def __init__(self, nanoseconds):
        self.nanoseconds = nanoseconds

    def to_msg(self):
        sec, nanosec = divmod(self.nanoseconds, 1_000_000_000)
        return SimpleNamespace(sec=sec, nanosec=nanosec)


class Vector3Stamped:
    def __init__(self):
        self.header = SimpleNamespace(stamp=None, frame_id="")
        self.vector = SimpleNamespace(x=0.0, y=0.0, z=0.0)


class Publisher:
    def __init__(self, topic):
        self.topic = topic
        self.messages = []

    def publish(self, message):
        self.messages.append((clock.now(), deepcopy(message)))


class Node:
    def __init__(self, name, **kwargs):
        self.name = name
        self.publishers = {}
        self.subscriptions = {}
        self.timers = []

    def create_publisher(self, message_type, topic, qos):
        publisher = self.publishers[topic] = Publisher(topic)
        publisher.qos = qos
        return publisher

    def create_subscription(self, message_type, topic, callback, qos):
        self.subscriptions[topic] = callback
        return callback

    def create_timer(self, period, callback):
        self.timers.append((period, callback))
        return callback

    def get_logger(self):
        return logging.getLogger("uc09.mock_ros_node")

    def get_clock(self):
        return SimpleNamespace(now=lambda: Time(int((clock.now() + 1000.0) * 1e9)))


def install_ros2_mock(monkeypatch):
    def module(name, **attrs):
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    rclpy = module("rclpy", ok=lambda: True, create_node=Node)
    rclpy.node = module("rclpy.node", Node=Node)
    rclpy.qos = module("rclpy.qos", QoSProfile=lambda **kwargs: SimpleNamespace(**kwargs),
                       ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=1, RELIABLE=2),
                       HistoryPolicy=SimpleNamespace(KEEP_LAST=1))
    rclpy.time = module("rclpy.time", Time=Time)
    for package, messages in (("std_msgs", {"String": String}),
                              ("geometry_msgs", {"Vector3Stamped": Vector3Stamped}),
                              ("sensor_msgs", {"JointState": SimpleNamespace, "Range": SimpleNamespace})):
        parent = module(package)
        parent.msg = module(package + ".msg", **messages)
