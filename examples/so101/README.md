# LeRobot SO-101 Integration with OpenPI

This directory contains the integration code for using OpenPI models with the LeRobot SO-101 robotic arm.

## Overview

The SO-101 is a 6-DOF robotic arm with a gripper, totaling 7 action dimensions:
- 6 joint positions/velocities
- 1 gripper position

**Camera Setup (3 cameras):**
- **Top camera**: Bird's eye view of the workspace
- **Side camera**: Side view of the workspace  
- **Wrist camera**: End-effector mounted camera

This multi-camera setup provides comprehensive visual information for manipulation tasks.

## Files

- `so101_policy.py`: Policy implementation for SO-101 with 3-camera support
- `inference_server.py`: Server to host the trained model for inference
- `so101_client.py`: Client to communicate with the inference server
- `simple_test_client.py`: Simplified test client for local testing
- `README.md`: This file

## Setup

### 1. Install Dependencies

```bash
# Install OpenPI (from the root of the repo)
cd /path/to/openpi
pip install -e .

# Install additional dependencies if needed
pip install grpcio grpcio-tools pillow numpy
```

### 2. Prepare Your Dataset

Convert your SO-101 dataset to LeRobot format. Your dataset should include:

- `observation/state`: Joint positions (6D) + gripper (1D)
- `observation/image_top`: Top camera RGB image
- `observation/image_side`: Side camera RGB image
- `observation/image_wrist`: Wrist camera RGB image
- `actions`: Target actions for the robot
- `prompt`: Language instruction for the task

Example conversion script structure:

```python
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# Create dataset
dataset = LeRobotDataset.create(
    repo_id="your_username/so101_dataset",
    fps=10,
    robot_type="so101",
)

# For each episode, add frames with 3 camera views
for frame in episode:
    dataset.add_frame({
        "observation": {
            "state": joint_and_gripper_positions,  # Shape: (7,)
            "image_top": top_camera_image,          # Shape: (H, W, 3)
            "image_side": side_camera_image,        # Shape: (H, W, 3)
            "image_wrist": wrist_camera_image,      # Shape: (H, W, 3)
        },
        "action": target_action,                    # Shape: (7,)
        "task": "pick and place the object",
    })

# Push to Hugging Face Hub
dataset.push_to_hub()
```

### 3. Train a Model

Train a model on your SO-101 dataset:

```bash
# Full fine-tuning
python -m openpi.training.train \
    --config pi0_so101_finetune \
    --exp_name my_so101_experiment \
    --data.repo_id your_username/so101_dataset

# Low-memory (LoRA) fine-tuning
python -m openpi.training.train \
    --config pi0_so101_lora_finetune \
    --exp_name my_so101_lora_experiment \
    --data.repo_id your_username/so101_dataset
```

### 4. Run Inference

#### Option A: Using the Inference Server (Recommended for Production)

Start the server:

```bash
cd examples/so101
python inference_server.py
```

Run the client (in another terminal):

```bash
python so101_client.py
```

#### Option B: Local Testing

For quick testing without starting a server:

```bash
python simple_test_client.py
```

## Configuration Options

### Available Configs

- `pi0_so101`: Standard Pi0 model for SO-101
- `pi05_so101`: Pi0.5 model for SO-101
- `pi0_fast_so101`: Pi0-FAST model for SO-101
- `pi0_so101_finetune`: Fine-tuning config for Pi0
- `pi05_so101_finetune`: Fine-tuning config for Pi0.5
- `pi0_fast_so101_finetune`: Fine-tuning config for Pi0-FAST

### Model Parameters

Key parameters you might want to adjust:

- `action_dim`: 7 for SO-101 (6 joints + 1 gripper)
- `action_horizon`: Number of future actions to predict (default: 10)
- `max_token_len`: Maximum token length (default: 180)

### Camera Mapping

The 3 cameras are mapped to Pi0's image slots as follows:

| SO-101 Camera | Pi0 Image Slot | Purpose |
|---------------|----------------|---------|
| Top camera | `base_0_rgb` | Primary third-person view |
| Wrist camera | `left_wrist_0_rgb` | End-effector view |
| Side camera | `right_wrist_0_rgb` | Secondary third-person view |

### Data Transforms

The policy applies the following transforms:

1. **Input transforms** (`SO101Inputs`):
   - Parse all 3 images to uint8 (H,W,C) format
   - Map cameras to Pi0's image slots
   - Package state, images, and prompt

2. **Delta actions** (optional):
   - Convert absolute joint positions to delta actions
   - Keep gripper actions absolute

3. **Output transforms** (`SO101Outputs`):
   - Extract first 7 action dimensions
   - Convert back to SO-101 format

## Customization

### Adjusting the Reset Pose

Edit the `reset_pose` in the config:

```python
policy_metadata={"reset_pose": [0, 0, 0, 0, 0, 0, 0]}  # Adjust to your robot's safe pose
```

### Using Absolute vs Delta Actions

By default, joint actions are converted to deltas. To use absolute actions:

```python
data=LeRobotSO101DataConfig(
    use_delta_joint_actions=False,  # Set to False for absolute actions
)
```

### Custom Prompts

Set a default prompt for your task:

```python
data=LeRobotSO101DataConfig(
    default_prompt="pick and place the red block",
)
```

## Robot Integration

To integrate with your actual SO-101 robot, modify these functions in `so101_client.py`:

### 1. `get_observation()`

Replace with your robot's sensor reading code:

```python
def get_observation(self) -> dict:
    # Get joint positions
    joint_pos = self.robot.get_joint_positions()  # Your robot API
    gripper_pos = self.robot.get_gripper_position()
    state = np.concatenate([joint_pos, [gripper_pos]])
    
    # Capture images from all 3 cameras
    top_image = self.top_camera.capture()      # Your camera API
    side_image = self.side_camera.capture()    # Your camera API
    wrist_image = self.wrist_camera.capture()  # Your camera API
    
    return {
        "observation/state": state,
        "observation/image_top": top_image,
        "observation/image_side": side_image,
        "observation/image_wrist": wrist_image,
    }
```

### 2. `execute_action()`

Replace with your robot's control code:

```python
def execute_action(self, actions: np.ndarray, step: int = 0):
    action = actions[step]
    joint_actions = action[:6]
    gripper_action = action[6]
    
    # Send commands to robot
    self.robot.set_joint_positions(joint_actions)  # Your robot API
    self.robot.set_gripper_position(gripper_action)
```

## Camera Setup Tips

### Hardware Setup
1. **Top camera**: Mount above workspace, angled downward
2. **Side camera**: Mount at workspace level, perpendicular to robot base
3. **Wrist camera**: Mount on end-effector, pointing forward

### Calibration
- Ensure all 3 cameras are synchronized in time
- Calibrate intrinsics and extrinsics for each camera
- Maintain consistent lighting across views

### Data Collection
- Collect data with all 3 cameras simultaneously
- Ensure image timestamps are aligned
- Use consistent image resolution (e.g., 640x480 or 1280x720)

## Troubleshooting

### Common Issues

1. **Import errors**: Make sure OpenPI is installed (`pip install -e .` from repo root)

2. **Proto files not found**: Generate them with:
   ```bash
   python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. openpi/proto/inference.proto
   ```

3. **Checkpoint not found**: Update the `checkpoint_path` in the scripts

4. **Shape mismatches**: Verify your action dimensions match the config (should be 7 for SO-101)

5. **Missing camera data**: Ensure all 3 cameras are providing images
   - Check camera connections
   - Verify image shapes match expected format
   - Confirm timestamps are synchronized

6. **Image quality issues**:
   - Check lighting conditions
   - Verify camera focus and exposure
   - Ensure consistent image preprocessing

### Getting Help

- Check the main OpenPI documentation
- Review the Libero and DROID examples for similar setups
- Open an issue on GitHub

## Example Camera Integration

Here's a complete example for integrating SO-101's 3 cameras:

```python
import cv2
import numpy as np

class SO101CameraSystem:
    def __init__(self):
        # Initialize cameras (adjust device IDs as needed)
        self.top_camera = cv2.VideoCapture(0)
        self.side_camera = cv2.VideoCapture(1)
        self.wrist_camera = cv2.VideoCapture(2)
        
        # Set camera properties
        for cam in [self.top_camera, self.side_camera, self.wrist_camera]:
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cam.set(cv2.CAP_PROP_FPS, 30)
    
    def capture(self):
        """Capture synchronized frames from all cameras."""
        ret_top, top_frame = self.top_camera.read()
        ret_side, side_frame = self.side_camera.read()
        ret_wrist, wrist_frame = self.wrist_camera.read()
        
        if not (ret_top and ret_side and ret_wrist):
            raise RuntimeError("Failed to capture from one or more cameras")
        
        # Convert BGR to RGB
        top_frame = cv2.cvtColor(top_frame, cv2.COLOR_BGR2RGB)
        side_frame = cv2.cvtColor(side_frame, cv2.COLOR_BGR2RGB)
        wrist_frame = cv2.cvtColor(wrist_frame, cv2.COLOR_BGR2RGB)
        
        return {
            "top": top_frame,
            "side": side_frame,
            "wrist": wrist_frame,
        }
    
    def close(self):
        """Release camera resources."""
        self.top_camera.release()
        self.side_camera.release()
        self.wrist_camera.release()
```

## Next Steps

1. Collect and convert your SO-101 dataset with all 3 cameras
2. Train a model using the provided configs
3. Test with `simple_test_client.py`
4. Integrate with your actual robot hardware and camera system
5. Run full episodes with `so101_client.py`

Good luck with your SO-101 experiments!