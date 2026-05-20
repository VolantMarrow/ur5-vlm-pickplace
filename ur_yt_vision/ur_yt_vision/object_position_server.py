import os
import json
import math
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from ur_yt_interfaces.srv import ObjectPosition
from cv_bridge import CvBridge
from google import genai
from google.genai import types
import cv2
import numpy as np


class ObjectPositionServer(Node):
    def __init__(self):
        super().__init__('object_position_server')

        self.bridge = CvBridge()
        self.rgb_image = None
        self.depth_image = None
        self.fx = self.fy = self.cx = self.cy = None

        api_key = os.environ.get('GEMINI_API_KEY', '')
        if not api_key:
            self.get_logger().warn('GEMINI_API_KEY not set — detection will fail.')
        self._gemini_client = genai.Client(api_key=api_key)

        self.create_subscription(Image, '/camera/image_raw', self._rgb_cb, 10)
        self.create_subscription(Image, '/camera/depth/image_raw', self._depth_cb, 10)
        self.create_subscription(CameraInfo, '/camera/depth/camera_info', self._info_cb, 10)

        self.srv = self.create_service(
            ObjectPosition, 'get_object_position', self._handle_request)

        self.get_logger().info('Object position server ready.')

    def _rgb_cb(self, msg):
        self.rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def _depth_cb(self, msg):
        self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    def _info_cb(self, msg):
        K = msg.k
        self.fx = K[0]
        self.fy = K[4]
        self.cx = K[2]
        self.cy = K[5]

    def _handle_request(self, request, response):
        if self.rgb_image is None or self.depth_image is None or self.fx is None:
            self.get_logger().warn('Sensor data not yet available.')
            response.success = False
            return response

        # cv2.imencode expects BGR — pass directly, it handles BGR→RGB internally
        _, buf = cv2.imencode('.jpg', self.rgb_image)
        jpg_bytes = buf.tobytes()
        cv2.imwrite('/tmp/gemini_input.jpg', self.rgb_image)

        img_h, img_w = self.rgb_image.shape[:2]

        try:
            gemini_response = self._gemini_client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[
                    types.Part.from_bytes(data=jpg_bytes, mime_type='image/jpeg'),
                    f'Top-down camera view of a robot workspace in Gazebo. '
                    f'There is a table with objects on it. '
                    f'Find the {request.object_name} and return a bounding box that fully encloses it. '
                    f'Never return masks or code fencing. '
                    f'Respond with a JSON array: '
                    f'[{{"box_2d": [ymin, xmin, ymax, xmax], "label": "{request.object_name}"}}] '
                    f'normalized to 0-1000 (0,0 = top-left, 1000,1000 = bottom-right). '
                    f'Integers only. JSON only, no other text.'
                ],
                config=types.GenerateContentConfig(temperature=0.3)
            )
            self.get_logger().info(f'Gemini raw response: {repr(gemini_response.text)}')
            raw = gemini_response.text.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
            detections = json.loads(raw)
            if not isinstance(detections, list) or len(detections) == 0:
                raise ValueError('No detections returned')
            bbox = detections[0]['box_2d']
            if len(bbox) != 4:
                raise ValueError(f'Expected 4 values in box_2d, got {len(bbox)}')
        except Exception as e:
            self.get_logger().error(f'Gemini detection failed: {e}')
            response.success = False
            return response

        y1, x1, y2, x2 = bbox
        self.get_logger().info(f'Gemini bbox [y1,x1,y2,x2]: {bbox}')
        u = int(((x1 + x2) / 2.0 / 1000.0) * img_w)
        v = int(((y1 + y2) / 2.0 / 1000.0) * img_h)

        # Draw bbox on debug image
        debug_img = self.rgb_image.copy()
        px1 = int(x1 / 1000.0 * img_w)
        py1 = int(y1 / 1000.0 * img_h)
        px2 = int(x2 / 1000.0 * img_w)
        py2 = int(y2 / 1000.0 * img_h)
        cv2.rectangle(debug_img, (px1, py1), (px2, py2), (0, 255, 0), 2)
        cv2.circle(debug_img, (u, v), 5, (0, 0, 255), -1)
        cv2.imwrite('/tmp/gemini_debug.jpg', debug_img)
        self.get_logger().info(f'Centroid pixel: u={u} v={v} (image {img_w}x{img_h})')

        # Clamp to image bounds
        u = max(0, min(u, img_w - 1))
        v = max(0, min(v, img_h - 1))

        # Sample median depth over a 5x5 patch for stability
        patch_half = 2
        v0, v1 = max(0, v - patch_half), min(img_h, v + patch_half + 1)
        u0, u1 = max(0, u - patch_half), min(img_w, u + patch_half + 1)
        patch = self.depth_image[v0:v1, u0:u1].flatten()
        valid = patch[(patch > 0.0) & ~np.isnan(patch)]

        if len(valid) == 0:
            self.get_logger().warn(f'No valid depth in patch around ({u},{v})')
            response.success = False
            return response

        Z = float(np.median(valid))

        # Real-world width estimate for gripper sizing
        box_width_pixels = abs(x2 - x1) / 1000.0 * img_w
        width_meters = box_width_pixels * Z / self.fx
        self.get_logger().info(f'Object width estimate: {width_meters:.3f}m')

        X = (u - self.cx) * Z / self.fx
        Y = (v - self.cy) * Z / self.fy

        response.x = X
        response.y = Y
        response.z = Z
        response.width = width_meters
        response.success = True

        self.get_logger().info(
            f'Detected {request.object_name}: camera_optical_link X={X:.3f} Y={Y:.3f} Z={Z:.3f}')
        return response


def main(args=None):
    rclpy.init(args=args)
    node = ObjectPositionServer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
