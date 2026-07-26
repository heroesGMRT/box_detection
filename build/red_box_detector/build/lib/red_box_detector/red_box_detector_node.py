#!/usr/bin/env python3
"""
red_box_detector_node.py

Detects a red box using classical color segmentation (HSV thresholding)
on the RealSense D435i color stream, then looks up the depth-aligned
distance to compute a 3D position. No training / ML required.

Subscribes:
    ~color_topic        (sensor_msgs/Image)      default: /camera/camera/color/image_raw
    ~depth_topic        (sensor_msgs/Image)      default: /camera/camera/aligned_depth_to_color/image_raw
    ~camera_info_topic  (sensor_msgs/CameraInfo) default: /camera/camera/color/camera_info

Publishes:
    ~detected_topic  (std_msgs/Bool)          default: /red_box/detected
    ~position_topic  (geometry_msgs/PointStamped) default: /red_box/position   (in camera optical frame, meters)
    ~debug_topic     (sensor_msgs/Image)      default: /red_box/debug_image   (only if debug:=true)

Tuning:
    All HSV thresholds and the min blob area are ROS parameters, so you can
    tune live with:
        ros2 param set /red_box_detector hue1_low 0
    or just edit the launch file for your competition lighting.
"""

import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

import message_filters
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped, Twist
from std_msgs.msg import Bool, Int32
from cv_bridge import CvBridge


class RedBoxDetector(Node):
    def __init__(self):
        super().__init__('red_box_detector')

        # --- Topics ---
        self.declare_parameter('color_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('detected_topic', '/red_box/detected')
        self.declare_parameter('position_topic', '/red_box/position')
        self.declare_parameter('debug_topic', '/red_box/debug_image')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('fsm_command_topic', '/fsm_command')

        # --- Behavior ---
        self.declare_parameter('debug', True)              # publish annotated image
        self.declare_parameter('show_debug_window', True)   # show local cv2.imshow preview
        self.declare_parameter('min_area_px', 400)          # ignore tiny/noisy blobs
        self.declare_parameter('depth_sample_radius', 3)    # px radius to median-sample depth
        self.declare_parameter('depth_scale_to_meters', 0.001)  # RealSense depth is uint16 mm
        self.declare_parameter('forward_speed', 0.1)        # cmd_vel forward speed (m/s)
        self.declare_parameter('target_distance', 0.18)     # stop and trigger distance (meters)
        self.declare_parameter('angular_gain', 0.5)         # proportional turning gain

        # --- Red HSV ranges (red wraps hue=0/180, so two ranges) ---
        self.declare_parameter('hue1_low', 0)
        self.declare_parameter('hue1_high', 10)
        self.declare_parameter('hue2_low', 170)
        self.declare_parameter('hue2_high', 180)
        self.declare_parameter('sat_low', 120)
        self.declare_parameter('sat_high', 255)
        self.declare_parameter('val_low', 70)
        self.declare_parameter('val_high', 255)

        p = self.get_parameter
        self.color_topic = p('color_topic').value
        self.depth_topic = p('depth_topic').value
        self.camera_info_topic = p('camera_info_topic').value
        self.debug = p('debug').value
        self.show_debug_window = p('show_debug_window').value
        self.min_area_px = p('min_area_px').value
        self.depth_sample_radius = p('depth_sample_radius').value
        self.depth_scale = p('depth_scale_to_meters').value
        self.forward_speed = p('forward_speed').value
        self.target_distance = p('target_distance').value
        self.angular_gain = p('angular_gain').value

        self.bridge = CvBridge()
        # Patch cv_bridge constants due to OpenCV version mismatch
        self.bridge.cvtype_to_name[16] = '8UC3'
        self.bridge.cvtype_to_name[24] = '8UC4'
        self.fx = self.fy = self.cx = self.cy = None
        self.prev_detected = False
        self.sent_51 = False

        # --- Publishers ---
        self.detected_pub = self.create_publisher(Bool, p('detected_topic').value, 10)
        self.position_pub = self.create_publisher(PointStamped, p('position_topic').value, 10)
        self.cmd_vel_pub = self.create_publisher(Twist, p('cmd_vel_topic').value, 10)
        self.fsm_command_pub = self.create_publisher(Int32, p('fsm_command_topic').value, 10)
        if self.debug:
            self.debug_pub = self.create_publisher(Image, p('debug_topic').value, 1)

        # --- Camera intrinsics (needed to turn pixel+depth into X,Y,Z) ---
        self.info_sub = self.create_subscription(
            CameraInfo, self.camera_info_topic, self.camera_info_cb, 10)

        # --- Synchronized color + depth ---
        color_sub = message_filters.Subscriber(self, Image, self.color_topic,
                                                qos_profile=qos_profile_sensor_data)
        depth_sub = message_filters.Subscriber(self, Image, self.depth_topic,
                                                qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub], queue_size=5, slop=0.05)
        self.sync.registerCallback(self.image_cb)

        self.get_logger().info(
            f'red_box_detector up. color={self.color_topic} depth={self.depth_topic}')

    def camera_info_cb(self, msg: CameraInfo):
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]

    def get_red_mask(self, hsv):
        p = self.get_parameter
        lower1 = np.array([p('hue1_low').value, p('sat_low').value, p('val_low').value])
        upper1 = np.array([p('hue1_high').value, p('sat_high').value, p('val_high').value])
        lower2 = np.array([p('hue2_low').value, p('sat_low').value, p('val_low').value])
        upper2 = np.array([p('hue2_high').value, p('sat_high').value, p('val_high').value])

        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)

        # clean up noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        return mask

    def sample_depth(self, depth_img, u, v):
        """Median depth in a small window around (u,v), ignoring zero/invalid readings."""
        r = self.depth_sample_radius
        h, w = depth_img.shape[:2]
        u0, u1 = max(0, u - r), min(w, u + r + 1)
        v0, v1 = max(0, v - r), min(h, v + r + 1)
        window = depth_img[v0:v1, u0:u1].astype(np.float32)
        valid = window[window > 0]
        if valid.size == 0:
            return None
        return float(np.median(valid)) * self.depth_scale  # -> meters

    def image_cb(self, color_msg: Image, depth_msg: Image):
        try:
            color = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge conversion failed: {e}')
            return

        blurred = cv2.GaussianBlur(color, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = self.get_red_mask(hsv)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detected = False
        best = None
        if contours:
            best = max(contours, key=cv2.contourArea)
            if cv2.contourArea(best) < self.min_area_px:
                best = None
            else:
                detected = True

        debug_img = color.copy() if self.debug else None

        if detected:
            M = cv2.moments(best)
            u = int(M['m10'] / M['m00'])
            v = int(M['m01'] / M['m00'])
            x, y, w, h = cv2.boundingRect(best)

            depth_m = None
            if depth is not None:
                depth_m = self.sample_depth(depth, u, v)

            if depth_m is not None and self.fx:
                # Pinhole back-projection: pixel + depth -> 3D point in camera optical frame
                X = (u - self.cx) * depth_m / self.fx
                Y = (v - self.cy) * depth_m / self.fy
                Z = depth_m

                pt = PointStamped()
                pt.header = color_msg.header
                pt.point.x = X
                pt.point.y = Y
                pt.point.z = Z
                self.position_pub.publish(pt)

            if debug_img is not None:
                cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(debug_img, (u, v), 5, (0, 255, 0), -1)
                label = f'{depth_m:.2f}m' if depth_m else 'no depth'
                cv2.putText(debug_img, label, (x, max(0, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        self.detected_pub.publish(Bool(data=detected))

        # --- Control Logic (cmd_vel & fsm_command) ---
        if detected:
            # 1. Transition check for first detection -> Send 52 (Lower Gripper)
            if not self.prev_detected:
                self.get_logger().info('Red box first detected! Sending 52 to /fsm_command (Lower Gripper)')
                fsm_msg = Int32()
                fsm_msg.data = 52
                self.fsm_command_pub.publish(fsm_msg)
            
            # 2. Distance checks based on depth
            if depth_m is not None:
                if depth_m > self.target_distance:
                    # Move forward and align horizontally
                    twist = Twist()
                    twist.linear.x = self.forward_speed
                    if self.cx:
                        err_x = (u - self.cx) / self.cx
                        twist.angular.z = -self.angular_gain * err_x
                    self.cmd_vel_pub.publish(twist)
                else:
                    # Reached target distance (<= 1.8m) -> Stop and Send 51
                    self.cmd_vel_pub.publish(Twist())
                    if not self.sent_51:
                        self.get_logger().info(f'Red box reached (depth={depth_m:.2f}m <= {self.target_distance}m)! Sending 51 to /fsm_command')
                        fsm_msg = Int32()
                        fsm_msg.data = 51
                        self.fsm_command_pub.publish(fsm_msg)
                        self.sent_51 = True
            else:
                # No depth reading, stop to be safe
                self.cmd_vel_pub.publish(Twist())
        else:
            # No box detected -> Stop and reset state
            if self.prev_detected:
                self.cmd_vel_pub.publish(Twist())
            self.sent_51 = False

        self.prev_detected = detected

        if debug_img is not None:
            if not detected:
                cv2.putText(debug_img, 'no red box', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            out_msg = self.bridge.cv2_to_imgmsg(debug_img, encoding='bgr8')
            out_msg.header = color_msg.header
            self.debug_pub.publish(out_msg)

        if debug_img is not None and self.show_debug_window:
            try:
                cv2.imshow('Red Box Detector', debug_img)
                cv2.waitKey(1)
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = RedBoxDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
