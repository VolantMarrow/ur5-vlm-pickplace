import os
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from ur_yt_interfaces.action import PickPlace
from google import genai
from google.genai import types

KNOWN_OBJECTS = ["red ball", "green cube", "coke can"]

EXTRACT_PROMPT = (
    "You are a robot command parser. "
    "Extract the object name the user wants to pick from their instruction. "
    "Valid objects: red ball, green cube, coke can. "
    "Return ONLY the object name in lowercase, nothing else. "
    "If you cannot identify a valid object, return 'unknown'.\n"
    "User said: \"{instruction}\""
)


class LLMCommander(Node):
    def __init__(self):
        super().__init__('llm_commander')
        self._action_client = ActionClient(self, PickPlace, 'pick_place')

        api_key = os.environ.get('GEMINI_API_KEY', '')
        if not api_key:
            self.get_logger().warn('GEMINI_API_KEY not set — object extraction will fail.')
        self._gemini = genai.Client(api_key=api_key)

        self.get_logger().info('Waiting for pick_place action server...')
        self._action_client.wait_for_server()
        self.get_logger().info('LLM commander ready.')

    def extract_object(self, instruction: str) -> str:
        try:
            response = self._gemini.models.generate_content(
                model='gemini-2.5-flash',
                contents=EXTRACT_PROMPT.format(instruction=instruction),
                config=types.GenerateContentConfig(temperature=0.0)
            )
            if response.text is None:
                self.get_logger().error('Gemini returned no text (safety filter or empty response)')
                return 'unknown'
            return response.text.strip().lower()
        except Exception as e:
            self.get_logger().error(f'Gemini extraction failed: {e}')
            return 'unknown'

    def send_goal(self, object_name: str) -> bool:
        goal = PickPlace.Goal()
        goal.object_name = object_name

        self.get_logger().info(f"Sending pick goal: '{object_name}'")
        send_future = self._action_client.send_goal_async(
            goal, feedback_callback=self._feedback_cb)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()

        if not goal_handle.accepted:
            self.get_logger().error('Goal rejected by server')
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result

        if result.success:
            self.get_logger().info(f'Success: {result.message}')
        else:
            self.get_logger().error(f'Failed: {result.message}')
        return result.success

    def _feedback_cb(self, feedback_msg):
        self.get_logger().info(f'  → {feedback_msg.feedback.status}')

    def run(self):
        print('\n=== Robot LLM Commander ===')
        print(f'Known objects: {", ".join(KNOWN_OBJECTS)}')
        print('Type your instruction (e.g. "pick up the red ball")')
        print('Type "quit" to exit\n')

        while rclpy.ok():
            try:
                instruction = input('You: ').strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not instruction:
                continue
            if instruction.lower() in ('quit', 'exit', 'q'):
                break

            print('Parsing instruction...')
            object_name = self.extract_object(instruction)
            print(f"Detected object: '{object_name}'")

            if object_name not in KNOWN_OBJECTS:
                print(f"Sorry, I don't know '{object_name}'. Valid objects: {', '.join(KNOWN_OBJECTS)}")
                continue

            self.send_goal(object_name)
            print()


def main(args=None):
    rclpy.init(args=args)
    node = LLMCommander()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
