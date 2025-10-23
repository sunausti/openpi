"""
Client for SO-101 robot to communicate with OpenPI inference server.

SO-101 has 3 cameras:
- Top camera: Bird's eye view
- Side camera: Side view  
- Wrist camera: End-effector view
"""

import time
from typing import Optional

import grpc
import numpy as np
from PIL import Image

# Import the generated protobuf files
try:
    from openpi.proto import inference_pb2, inference_pb2_grpc
except ImportError:
    print("Warning: Proto files not found. Please generate them first.")
    print("Run: python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. openpi/proto/inference.proto")


class SO101Client:
    """Client for SO-101 robot with 3-camera setup to interact with OpenPI inference server."""
    
    def __init__(
        self,
        server_address: str = "localhost:50051",
        prompt: str = "pick and place the object",
    ):
        """
        Initialize the SO-101 client.
        
        Args:
            server_address: Address of the inference server (host:port)
            prompt: Language instruction for the task
        """
        self.server_address = server_address
        self.prompt = prompt
        self.channel = None
        self.stub = None
        
    def connect(self):
        """Connect to the inference server."""
        self.channel = grpc.insecure_channel(self.server_address)
        self.stub = inference_pb2_grpc.InferenceServiceStub(self.channel)
        print(f"Connected to server at {self.server_address}")
        
    def disconnect(self):
        """Disconnect from the server."""
        if self.channel:
            self.channel.close()
            print("Disconnected from server")
    
    def get_observation(self) -> dict:
        """
        Get current observation from the SO-101 robot.
        
        This is a placeholder - replace with actual robot interface code.
        
        Returns:
            Dictionary containing:
                - observation/state: Joint positions (6D) + gripper (1D) = 7D array
                - observation/image_top: RGB image from top camera (H, W, 3)
                - observation/image_side: RGB image from side camera (H, W, 3)
                - observation/image_wrist: RGB image from wrist camera (H, W, 3)
        """
        # TODO: Replace with actual robot sensor reading code
        # Example placeholders:
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # 6 joints + 1 gripper
        
        # Capture images from 3 cameras (replace with actual camera capture)
        # Top camera - bird's eye view
        top_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # Side camera - side view of workspace
        side_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # Wrist camera - end-effector view
        wrist_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        return {
            "observation/state": state,
            "observation/image_top": top_image,
            "observation/image_side": side_image,
            "observation/image_wrist": wrist_image,
        }
    
    def predict_action(self, observation: dict) -> np.ndarray:
        """
        Get action prediction from the server.
        
        Args:
            observation: Dictionary containing robot observations
            
        Returns:
            Predicted actions array (action_horizon, 7)
        """
        # Prepare the request
        request = inference_pb2.PredictRequest()
        
        # Add state
        request.state.extend(observation["observation/state"].tolist())
        
        # Add top camera image (base view)
        top_img = Image.fromarray(observation["observation/image_top"])
        request.images["base_0_rgb"].CopyFrom(
            self._image_to_proto(top_img)
        )
        
        # Add wrist camera image (left wrist view)
        wrist_img = Image.fromarray(observation["observation/image_wrist"])
        request.images["left_wrist_0_rgb"].CopyFrom(
            self._image_to_proto(wrist_img)
        )
        
        # Add side camera image (right wrist view)
        side_img = Image.fromarray(observation["observation/image_side"])
        request.images["right_wrist_0_rgb"].CopyFrom(
            self._image_to_proto(side_img)
        )
        
        # Add prompt
        request.prompt = self.prompt
        
        # Send request and get response
        try:
            response = self.stub.Predict(request)
            actions = np.array(response.actions).reshape(-1, 7)  # (action_horizon, 7)
            return actions
        except grpc.RpcError as e:
            print(f"RPC error: {e}")
            return None
    
    def _image_to_proto(self, image: Image.Image):
        """Convert PIL Image to protobuf format."""
        import io
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        # Create image proto message
        img_proto = inference_pb2.Image()
        img_proto.data = img_byte_arr
        img_proto.width = image.width
        img_proto.height = image.height
        return img_proto
    
    def execute_action(self, actions: np.ndarray, step: int = 0):
        """
        Execute predicted action on the robot.
        
        Args:
            actions: Action array (action_horizon, 7)
            step: Which action step to execute
        """
        if actions is None or len(actions) == 0:
            print("No actions to execute")
            return
            
        action = actions[step]
        joint_actions = action[:6]  # First 6 are joint actions
        gripper_action = action[6]   # Last 1 is gripper action
        
        # TODO: Replace with actual robot control code
        print(f"Executing action {step}:")
        print(f"  Joint actions: {joint_actions}")
        print(f"  Gripper action: {gripper_action}")
        
        # Example: Send commands to robot
        # self.robot.set_joint_positions(joint_actions)
        # self.robot.set_gripper_position(gripper_action)
    
    def run_episode(self, num_steps: int = 100, action_horizon: int = 10):
        """
        Run a full episode of prediction and execution.
        
        Args:
            num_steps: Number of control steps to run
            action_horizon: Number of future actions predicted by the model
        """
        print(f"Starting episode with prompt: '{self.prompt}'")
        print(f"Running for {num_steps} steps...")
        print(f"Using 3 cameras: top, side, and wrist")
        
        for step in range(num_steps):
            # Get current observation from all 3 cameras
            observation = self.get_observation()
            
            # Get action prediction from server
            actions = self.predict_action(observation)
            
            if actions is None:
                print("Failed to get prediction, stopping episode")
                break
            
            # Execute the first action in the predicted sequence
            self.execute_action(actions, step=0)
            
            # Small delay for control loop
            time.sleep(0.1)
            
            if step % 10 == 0:
                print(f"Step {step}/{num_steps}")
        
        print("Episode completed")


def main():
    """Main function to run the SO-101 client."""
    
    # Configuration
    SERVER_ADDRESS = "localhost:50051"
    PROMPT = "pick and place the object"
    NUM_STEPS = 100
    
    # Create and connect client
    client = SO101Client(
        server_address=SERVER_ADDRESS,
        prompt=PROMPT,
    )
    
    try:
        client.connect()
        
        # Run episode
        client.run_episode(num_steps=NUM_STEPS)
        
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()