import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
import math

MIN_CONTOUR_AREA = 100


class ObjectPositionNode(Node):
    def __init__(self):
        super().__init__('object_position')

        self.bridge = CvBridge()
        self.depth_image = None
        self.fx = self.fy = self.cx = self.cy = None

        self.create_subscription(Image, '/camera/image_raw', self._rgb_cb, 10)
        self.create_subscription(Image, '/camera/depth/image_raw', self._depth_cb, 10)
        self.create_subscription(CameraInfo, '/camera/depth/camera_info', self._info_cb, 10)

        self.get_logger().info('Object position debug node running.')

    def _depth_cb(self, msg):
        self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    def _info_cb(self, msg):
        K = msg.k
        self.fx = K[0]
        self.fy = K[4]
        self.cx = K[2]
        self.cy = K[5]

    def _detect(self, hsv, label, lower, upper, frame, lower2=None, upper2=None):
        mask = cv2.inRange(hsv, lower, upper)
        if lower2 is not None:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower2, upper2))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) >= MIN_CONTOUR_AREA]

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            u = x + w // 2
            v = y + h // 2

            coord_text = f'{label} (no depth)'

            if self.depth_image is not None and self.fx is not None:
                img_h, img_w = self.depth_image.shape[:2]
                su = max(0, min(u, img_w - 1))
                sv = max(0, min(v, img_h - 1))
                Z = float(self.depth_image[sv, su])

                if Z != 0.0 and not math.isnan(Z):
                    X = (u - self.cx) * Z / self.fx
                    Y = (v - self.cy) * Z / self.fy
                    coord_text = f'{label} X:{X:.3f} Y:{Y:.3f} Z:{Z:.3f}'
                    print(f'[{label}] camera_optical_link X={X:.3f} Y={Y:.3f} Z={Z:.3f}')

            color = (0, 255, 0) if label == 'green' else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, coord_text, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    def _rgb_cb(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        self._detect(
            hsv, 'red', frame=frame,
            lower=np.array([0,   180,  50]),
            upper=np.array([10,  255, 180]),
            lower2=np.array([170, 180,  50]),
            upper2=np.array([180, 255, 180]),
        )
        self._detect(
            hsv, 'green', frame=frame,
            lower=np.array([55,  150,  60]),
            upper=np.array([95,  255, 255]),
        )

        cv2.imshow('Object Position Debug', frame)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectPositionNode()
    rclpy.spin(node)
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
