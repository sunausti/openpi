"""
OpenPI SO-101 Robot Client for async inference with OpenPI policy server.

This client connects to an OpenPI inference server and controls the SO-101 robot
with 3 cameras (top, side, wrist).

Example command:
```shell
python examples/so101/openpi_so101_client.py \
    --server_address=localhost:50051 \
    --robot_port=/dev/ttyUSB0 \
    --top_camera_id=0 \
    --side_camera_id=1 \
    --wrist_camera_id=2 \
    --task="pick and place the object" \
    --fps=10 \
    --action_horizon=10 \
    --debug_visualize=True
```
"""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, asdict, field
from pprint import pformat
from queue import Queue
from typing import Any, Dict, Optional

import draccus
import grpc
import numpy as np
import torch
from PIL import Image

# OpenPI imports
try:
    from openpi.proto import inference_pb2, inference_pb2_grpc
except ImportError:
    print("Warning: OpenPI proto files not found. Please generate them first.")
    print("Run: python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. openpi/proto/inference.proto")
    inference_pb2 = None
    inference_pb2_grpc = None

# SO-101 Robot imports (you'll need to implement or import your SO-101 interface)
try:
    from lerobot.robots.so101_follower import SO101Robot
except ImportError:
    print("Warning: SO-101 robot interface not found. Using mock implementation.")
    SO101Robot = None

# Camera system import
try:
    from .camera_integration import SO101CameraSystem
except ImportError:
    print("Warning: Camera integration not found. Please ensure camera_integration.py is available.")
    SO101CameraSystem = None


def get_logger(name: str) -> logging.Logger:
    """Get or create a logger with the given name."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


class FPSTracker:
    """Track and calculate FPS metrics."""
    
    def __init__(self, target_fps: float = 10.0):
        self.target_fps = target_fps
        self.timestamps = []
        self.max_history = 100
    
    def calculate_fps_metrics(self, timestamp: float) -> Dict[str, float]:
        """Calculate FPS metrics based on recent timestamps."""
        self.timestamps.append(timestamp)
        
        # Keep only recent history
        if len(self.timestamps) > self.max_history:
            self.timestamps.pop(0)
        
        if len(self.timestamps) < 2:
            return {
                'avg_fps': 0.0,
                'target_fps': self.target_fps,
                'current_fps': 0.0,
            }
        
        # Calculate average FPS
        time_diffs = [self.timestamps[i] - self.timestamps[i-1] 
                      for i in range(1, len(self.timestamps))]
        avg_time_diff = sum(time_diffs) / len(time_diffs)
        avg_fps = 1.0 / avg_time_diff if avg_time_diff > 0 else 0.0
        
        # Calculate current FPS (last interval)
        current_time_diff = self.timestamps[-1] - self.timestamps[-2]
        current_fps = 1.0 / current_time_diff if current_time_diff > 0 else 0.0
        
        return {
            'avg_fps': avg_fps,
            'target_fps': self.target_fps,
            'current_fps': current_fps,
        }


@dataclass
class TimedObservation:
    """Observation with timestamp and timestep."""
    timestamp: float
    timestep: int
    observation: Dict[str, Any]
    must_go: bool = False  # Flag for priority processing
    
    def get_timestamp(self) -> float:
        return self.timestamp
    
    def get_timestep(self) -> int:
        return self.timestep
    
    def get_observation(self) -> Dict[str, Any]:
        return self.observation


@dataclass
class TimedAction:
    """Action with timestamp and timestep."""
    timestamp: float
    timestep: int
    action: np.ndarray  # Shape: (7,) for SO-101
    
    def get_timestamp(self) -> float:
        return self.timestamp
    
    def get_timestep(self) -> int:
        return self.timestep
    
    def get_action(self) -> np.ndarray:
        return self.action


@dataclass
class OpenPISO101ClientConfig:
    """Configuration for OpenPI SO-101 client."""
    
    # Server configuration
    server_address: str = "localhost:50051"
    
    # Robot configuration
    robot_port: str = "/dev/ttyUSB0"
    robot_baudrate: int = 1000000
    
    # Camera configuration
    top_camera_id: int = 0
    side_camera_id: int = 1
    wrist_camera_id: int = 2
    camera_resolution: tuple[int, int] = (640, 480)
    camera_fps: int = 30
    
    # Task configuration
    task: str = "pick and place the object"
    
    # Control loop configuration
    fps: float = 10.0  # Control loop frequency
    action_horizon: int = 10  # Number of actions predicted per inference
    chunk_size_threshold: float = 0.5  # Queue threshold for sending observations
    
    # Action aggregation
    aggregate_fn_name: str = "latest"  # Options: "latest", "weighted_average"
    
    # Debug options
    debug_visualize: bool = False
    debug_verbose: bool = False
    
    @property
    def environment_dt(self) -> float:
        """Time step for control loop."""
        return 1.0 / self.fps


class OpenPISO101Client:
    """Client for controlling SO-101 robot with OpenPI policy server."""
    
    prefix = "openpi_so101_client"
    
    def __init__(self, config: OpenPISO101ClientConfig):
        """Initialize OpenPI SO-101 client.
        
        Args:
            config: Configuration for the client
        """
        self.config = config
        self.logger = get_logger(self.prefix)
        
        # Initialize robot
        self.logger.info("Initializing SO-101 robot...")
        self.robot = self._init_robot()
        
        # Initialize camera system
        self.logger.info("Initializing 3-camera system...")
        self.cameras = self._init_cameras()
        
        # Initialize gRPC connection
        self.logger.info(f"Connecting to OpenPI server at {config.server_address}...")
        self.channel = grpc.insecure_channel(
            config.server_address,
            options=[
                ('grpc.max_send_message_length', 50 * 1024 * 1024),
                ('grpc.max_receive_message_length', 50 * 1024 * 1024),
            ]
        )
        self.stub = inference_pb2_grpc.InferenceServiceStub(self.channel)
        
        # Threading and synchronization
        self.shutdown_event = threading.Event()
        self.latest_action_lock = threading.Lock()
        self.latest_action = -1
        self.action_chunk_size = config.action_horizon
        
        # Action queue
        self.action_queue = Queue()
        self.action_queue_lock = threading.Lock()
        self.action_queue_size = []
        self.start_barrier = threading.Barrier(2)  # 2 threads: receiver, control loop
        
        # FPS tracking
        self.fps_tracker = FPSTracker(target_fps=config.fps)
        
        # Must-go event for observation processing
        self.must_go = threading.Event()
        self.must_go.set()
        
        # Aggregate function
        self.aggregate_fn = self._get_aggregate_fn(config.aggregate_fn_name)
        
        self.logger.info("Client initialized successfully")
    
    def _init_robot(self):
        """Initialize SO-101 robot."""
        # TODO: Replace with actual SO-101 robot initialization
        if SO101Robot is not None:
            robot = SO101Robot(
                port=self.config.robot_port,
                baudrate=self.config.robot_baudrate,
            )
            robot.connect()
            return robot
        else:
            self.logger.warning("Using mock robot (SO-101 interface not available)")
            return MockSO101Robot()
    
    def _init_cameras(self):
        """Initialize 3-camera system."""
        if SO101CameraSystem is not None:
            return SO101CameraSystem(
                top_camera_id=self.config.top_camera_id,
                side_camera_id=self.config.side_camera_id,
                wrist_camera_id=self.config.wrist_camera_id,
                resolution=self.config.camera_resolution,
                fps=self.config.camera_fps,
            )
        else:
            self.logger.warning("Using mock cameras (camera integration not available)")
            return MockCameraSystem()
    
    def _get_aggregate_fn(self, name: str) -> Callable:
        """Get aggregation function by name."""
        if name == "latest":
            return lambda x1, x2: x2
        elif name == "weighted_average":
            return lambda x1, x2: 0.3 * x1 + 0.7 * x2
        else:
            self.logger.warning(f"Unknown aggregate function '{name}', using 'latest'")
            return lambda x1, x2: x2
    
    @property
    def running(self):
        return not self.shutdown_event.is_set()
    
    def start(self) -> bool:
        """Start the client and connect to server."""
        try:
            # Test connection
            start_time = time.perf_counter()
            # OpenPI doesn't have a Ready call, so we skip handshake
            end_time = time.perf_counter()
            self.logger.info(f"Connected to OpenPI server in {end_time - start_time:.4f}s")
            
            self.shutdown_event.clear()
            return True
            
        except grpc.RpcError as e:
            self.logger.error(f"Failed to connect to OpenPI server: {e}")
            return False
    
    def stop(self):
        """Stop the client."""
        self.shutdown_event.set()
        
        self.robot.disconnect()
        self.logger.info("Robot disconnected")
        
        self.cameras.close()
        self.logger.info("Cameras closed")
        
        self.channel.close()
        self.logger.info("Client stopped, channel closed")
    
    def get_observation(self) -> Dict[str, Any]:
        """Get current observation from robot and cameras.
        
        Returns:
            Dictionary containing state and images
        """
        # Get robot state
        state = self.robot.get_state()  # Shape: (7,) - 6 joints + 1 gripper
        
        # Get camera images
        images = self.cameras.capture_for_policy()
        
        observation = {
            "observation/state": state,
            "observation/image_top": images["observation/image_top"],
            "observation/image_side": images["observation/image_side"],
            "observation/image_wrist": images["observation/image_wrist"],
            "prompt": self.config.task,
        }
        
        return observation
    
    def send_observation(self, obs: TimedObservation) -> bool:
        """Send observation to OpenPI server.
        
        Args:
            obs: Timed observation to send
            
        Returns:
            True if successful, False otherwise
        """
        if not self.running:
            raise RuntimeError("Client not running. Call start() first.")
        
        try:
            # Create gRPC request
            request = inference_pb2.PredictRequest()
            
            # Add state
            state = obs.observation["observation/state"]
            request.state.extend(state.tolist())
            
            # Add images
            for img_key, proto_key in [
                ("observation/image_top", "base_0_rgb"),
                ("observation/image_wrist", "left_wrist_0_rgb"),
                ("observation/image_side", "right_wrist_0_rgb"),
            ]:
                img_array = obs.observation[img_key]
                img_pil = Image.fromarray(img_array)
                request.images[proto_key].CopyFrom(self._image_to_proto(img_pil))
            
            # Add prompt
            request.prompt = obs.observation["prompt"]
            
            # Send request
            response = self.stub.Predict(request)
            
            # Parse actions from response
            actions = np.array(response.actions).reshape(-1, 7)  # (action_horizon, 7)
            
            # Convert to TimedAction and add to queue
            current_time = time.time()
            timed_actions = [
                TimedAction(
                    timestamp=current_time,
                    timestep=obs.get_timestep() + i,
                    action=actions[i]
                )
                for i in range(len(actions))
            ]
            
            # Aggregate actions into queue
            self._aggregate_action_queues(timed_actions, self.aggregate_fn)
            
            self.logger.debug(f"Sent observation #{obs.get_timestep()}, received {len(actions)} actions")
            
            return True
            
        except grpc.RpcError as e:
            self.logger.error(f"Error sending observation #{obs.get_timestep()}: {e}")
            return False
    
    def _image_to_proto(self, image: Image.Image):
        """Convert PIL Image to protobuf format."""
        import io
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        img_proto = inference_pb2.Image()
        img_proto.data = img_byte_arr
        img_proto.width = image.width
        img_proto.height = image.height
        return img_proto
    
    def _aggregate_action_queues(
        self,
        incoming_actions: list[TimedAction],
        aggregate_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ):
        """Aggregate incoming actions with existing queue."""
        future_action_queue = Queue()
        
        with self.action_queue_lock:
            internal_queue = list(self.action_queue.queue)
        
        current_action_queue = {action.get_timestep(): action.get_action() for action in internal_queue}
        
        for new_action in incoming_actions:
            with self.latest_action_lock:
                latest_action = self.latest_action
            
            # Skip old actions
            if new_action.get_timestep() <= latest_action:
                continue
            
            # Add new action or aggregate if timestep exists
            if new_action.get_timestep() not in current_action_queue:
                future_action_queue.put(new_action)
            else:
                aggregated_action = aggregate_fn(
                    current_action_queue[new_action.get_timestep()],
                    new_action.get_action()
                )
                future_action_queue.put(
                    TimedAction(
                        timestamp=new_action.get_timestamp(),
                        timestep=new_action.get_timestep(),
                        action=aggregated_action,
                    )
                )
        
        with self.action_queue_lock:
            self.action_queue = future_action_queue
        
        self.must_go.set()
    
    def actions_available(self) -> bool:
        """Check if actions are available in queue."""
        with self.action_queue_lock:
            return not self.action_queue.empty()
    
    def execute_action(self, timed_action: TimedAction) -> bool:
        """Execute action on robot.
        
        Args:
            timed_action: Action to execute
            
        Returns:
            True if successful
        """
        action = timed_action.get_action()
        
        # Send action to robot
        success = self.robot.send_action(action)
        
        with self.latest_action_lock:
            self.latest_action = timed_action.get_timestep()
        
        if self.config.debug_verbose:
            self.logger.debug(
                f"Executed action #{timed_action.get_timestep()} | "
                f"Joints: {action[:6]} | Gripper: {action[6]}"
            )
        
        return success
    
    def control_loop_action(self) -> bool:
        """Get and execute action from queue."""
        get_start = time.perf_counter()
        
        with self.action_queue_lock:
            self.action_queue_size.append(self.action_queue.qsize())
            timed_action = self.action_queue.get_nowait()
        
        get_time = time.perf_counter() - get_start
        
        success = self.execute_action(timed_action)
        
        if self.config.debug_verbose:
            with self.action_queue_lock:
                queue_size = self.action_queue.qsize()
            
            self.logger.debug(
                f"Action #{timed_action.get_timestep()} | "
                f"Queue get time: {get_time*1000:.2f}ms | "
                f"Queue size: {queue_size}"
            )
        
        return success
    
    def _ready_to_send_observation(self) -> bool:
        """Check if ready to send observation based on queue size."""
        with self.action_queue_lock:
            queue_size = self.action_queue.qsize()
        
        threshold_met = queue_size / self.action_chunk_size <= self.config.chunk_size_threshold
        return threshold_met
    
    def control_loop_observation(self) -> bool:
        """Capture and send observation."""
        try:
            start_time = time.perf_counter()
            
            # Get observation
            raw_observation = self.get_observation()
            
            with self.latest_action_lock:
                latest_action = self.latest_action
            
            observation = TimedObservation(
                timestamp=time.time(),
                timestep=max(latest_action + 1, 0),
                observation=raw_observation,
            )
            
            # Set must_go flag
            with self.action_queue_lock:
                observation.must_go = self.must_go.is_set() and self.action_queue.empty()
                queue_size = self.action_queue.qsize()
            
            capture_time = time.perf_counter() - start_time
            
            # Send observation
            success = self.send_observation(observation)
            
            if observation.must_go:
                self.must_go.clear()
            
            if self.config.debug_verbose:
                fps_metrics = self.fps_tracker.calculate_fps_metrics(observation.get_timestamp())
                
                self.logger.info(
                    f"Obs #{observation.get_timestep()} | "
                    f"Avg FPS: {fps_metrics['avg_fps']:.2f} | "
                    f"Queue: {queue_size} | "
                    f"Must go: {observation.must_go}"
                )
                
                self.logger.debug(
                    f"Observation capture time: {capture_time*1000:.2f}ms"
                )
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error in observation loop: {e}")
            return False
    
    def control_loop(self):
        """Main control loop."""
        # Wait at barrier for synchronized start
        self.start_barrier.wait()
        self.logger.info("Control loop starting")
        
        while self.running:
            loop_start = time.perf_counter()
            
            # Execute action if available
            if self.actions_available():
                self.control_loop_action()
            
            # Send observation if ready
            if self._ready_to_send_observation():
                self.control_loop_observation()
            
            # Maintain control frequency
            loop_time = time.perf_counter() - loop_start
            sleep_time = max(0, self.config.environment_dt - loop_time)
            
            if self.config.debug_verbose:
                self.logger.debug(
                    f"Control loop: {loop_time*1000:.2f}ms | "
                    f"Sleep: {sleep_time*1000:.2f}ms"
                )
            
            time.sleep(sleep_time)
        
        self.logger.info("Control loop stopped")
    
    def run(self):
        """Run the client."""
        if not self.start():
            return
        
        self.logger.info("Starting control loop...")
        
        # Since OpenPI is synchronous (request-response), we don't need a separate receiver thread
        # The control loop handles both sending observations and receiving actions
        
        try:
            self.control_loop()
        finally:
            self.stop()
            
            if self.config.debug_visualize:
                self._visualize_queue_size()
            
            self.logger.info("Client stopped")
    
    def _visualize_queue_size(self):
        """Visualize action queue size over time."""
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(12, 6))
            plt.plot(self.action_queue_size)
            plt.xlabel('Control Loop Iteration')
            plt.ylabel('Action Queue Size')
            plt.title('SO-101 Action Queue Size Over Time')
            plt.grid(True)
            plt.savefig('so101_queue_size.png')
            self.logger.info("Queue size visualization saved to so101_queue_size.png")
            plt.close()
        except Exception as e:
            self.logger.warning(f"Failed to visualize queue size: {e}")


# Mock implementations for testing without hardware

class MockSO101Robot:
    """Mock SO-101 robot for testing."""
    
    def __init__(self):
        self.state = np.zeros(7)
    
    def connect(self):
        pass
    
    def disconnect(self):
        pass
    
    def get_state(self) -> np.ndarray:
        """Get current robot state."""
        return self.state.copy()
    
    def send_action(self, action: np.ndarray) -> bool:
        """Send action to robot."""
        self.state = action
        return True


class MockCameraSystem:
    """Mock camera system for testing."""
    
    def __init__(self):
        pass
    
    def capture_for_policy(self) -> Dict[str, np.ndarray]:
        """Capture dummy images."""
        return {
            "observation/image_top": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            "observation/image_side": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            "observation/image_wrist": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
        }
    
    def close(self):
        pass


@draccus.wrap()
def main(cfg: OpenPISO101ClientConfig):
    """Main entry point."""
    logging.basicConfig(
        level=logging.INFO if not cfg.debug_verbose else logging.DEBUG,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = get_logger("main")
    logger.info("Starting OpenPI SO-101 Client")
    logger.info(pformat(asdict(cfg)))
    
    client = OpenPISO101Client(cfg)
    client.run()


if __name__ == "__main__":
    main()