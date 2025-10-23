import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_so101_example() -> dict:
    """Creates a random input example for the SO-101 policy."""
    return {
        "observation/state": np.random.rand(6),  # SO-101 has 6 joints
        "observation/image_top": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/image_side": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/image_wrist": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "pick and place the object",
    }


def _parse_image(image) -> np.ndarray:
    """Parse image to uint8 (H,W,C) format."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class SO101Inputs(transforms.DataTransformFn):
    """
    This class converts inputs for the SO-101 robot to the expected model format.
    SO-101 is a 6-DOF robotic arm with gripper and uses 3 cameras:
    - Top camera: Bird's eye view
    - Side camera: Side view of the workspace
    - Wrist camera: End-effector mounted camera
    
    Used for both training and inference.
    """

    # Determines which model will be used.
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Parse all three camera images to uint8 (H,W,C) format
        # SO-101 has three camera views:
        # 1. Top camera - primary third-person view
        # 2. Side camera - secondary third-person view  
        # 3. Wrist camera - end-effector view
        
        top_image = _parse_image(data["observation/image_top"])
        side_image = _parse_image(data["observation/image_side"])
        wrist_image = _parse_image(data["observation/image_wrist"])

        # Create inputs dict
        # Pi0 models support three image inputs:
        # - base_0_rgb: Primary third-person view (top camera)
        # - left_wrist_0_rgb: Left wrist view (we use this for wrist camera)
        # - right_wrist_0_rgb: Right wrist view (we use this for side camera)
        inputs = {
            # SO-101 state: 6 joint positions + 1 gripper position = 7 dimensions
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": top_image,           # Top camera → base view
                "left_wrist_0_rgb": wrist_image,   # Wrist camera → left wrist view
                "right_wrist_0_rgb": side_image,   # Side camera → right wrist view
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                # For pi0 model, we need to set mask to True since we have actual image
                # For pi0-FAST, always use True
                "right_wrist_0_rgb": np.True_,
            },
        }

        # Actions are only available during training
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # Pass the prompt (language instruction) to the model
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class SO101Outputs(transforms.DataTransformFn):
    """
    This class converts model outputs back to SO-101 specific format.
    Used for inference only.
    """

    def __call__(self, data: dict) -> dict:
        # SO-101 has 6 joint actions + 1 gripper action = 7 dimensions
        # Extract only the first 7 actions (rest is padding)
        return {"actions": np.asarray(data["actions"][:, :7])}