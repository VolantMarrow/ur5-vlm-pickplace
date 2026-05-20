import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

MORPH_KERNEL = np.ones((5, 5), np.uint8)


class ColorDetectionNode(Node):
    def __init__(self):
        super().__init__('color_detection')

        self.bridge = CvBridge()
        self.latest_frame = None

        self.create_subscription(Image, '/camera/image_raw', self._rgb_cb, 10)

        self.get_logger().info(
            'Color detection running. Left-click any window to print BGR/HSV at that pixel.')

    def _mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.latest_frame is not None:
            bgr = self.latest_frame[y, x]
            pixel = np.uint8([[bgr]])
            hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0][0]
            print(f'Click ({x},{y})  BGR=({bgr[0]},{bgr[1]},{bgr[2]})  '
                  f'HSV=({hsv[0]},{hsv[1]},{hsv[2]})')

    def _build_masks(self, hsv):
        red_lower1 = np.array([0,   180,  50])
        red_upper1 = np.array([10,  255, 180])
        red_lower2 = np.array([170, 180,  50])
        red_upper2 = np.array([180, 255, 180])
        red_mask = cv2.bitwise_or(
            cv2.inRange(hsv, red_lower1, red_upper1),
            cv2.inRange(hsv, red_lower2, red_upper2)
        )

        green_lower = np.array([55,  150,  60])
        green_upper = np.array([95,  255, 255])
        green_mask = cv2.inRange(hsv, green_lower, green_upper)

        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, MORPH_KERNEL)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, MORPH_KERNEL)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, MORPH_KERNEL)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, MORPH_KERNEL)

        return red_mask, green_mask

    def _draw_contours(self, frame, mask, color, label):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < 100:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    def _rgb_cb(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.latest_frame = frame.copy()

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        red_mask, green_mask = self._build_masks(hsv)

        display = frame.copy()
        self._draw_contours(display, red_mask, (0, 0, 255), 'red')
        self._draw_contours(display, green_mask, (0, 255, 0), 'green')

        cv2.imshow('Color Detection', display)
        cv2.imshow('Red Mask', red_mask)
        cv2.imshow('Green Mask', green_mask)

        cv2.setMouseCallback('Color Detection', self._mouse_cb)

        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = ColorDetectionNode()
    rclpy.spin(node)
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
