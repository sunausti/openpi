"""
Simplified test client for SO-101 with 3 cameras - similar to the simple_client example.

This client demonstrates basic usage without needing actual robot hardware.
"""

import numpy as np
from pathlib import Path

# Import OpenPI components
from openpi.policies import so101_policy
from openpi.training import config as _config
from openpi.inference import policy_runner


def create_dummy_observation():
    """Create a dummy observation for testing with 3 cameras."""
    return {
        "observation/state": np.random.rand(7),  # 6 joints + 1 gripper
        "observation/image_top": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "observation/image_side": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "observation/image_wrist": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "prompt": "pick and place the object",
    }


def main():
    """Run a simple test of the SO-101 policy with 3 cameras."""
    
    print("=" * 60)
    print("SO-101 Simple Test Client (3 Cameras)")
    print("=" * 60)
    print("Cameras: Top, Side, Wrist")
    print("=" * 60)
    
    # Load configuration
    config_name = "pi0_so101"
    checkpoint_path = "./checkpoints/pi0_so101_finetune/final"  # Update this path
    
    print(f"\nLoading config: {config_name}")
    train_config = _config.get_config(config_name)
    
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    # Initialize policy runner
    runner = policy_runner.PolicyRunner(
        config=train_config,
        checkpoint_dir=Path(checkpoint_path),
    )
    
    print("\nRunning test predictions with 3 camera views...")
    
    # Run 10 test predictions
    for i in range(10):
        # Create dummy observation with all 3 cameras
        obs = create_dummy_observation()
        
        # Get prediction
        actions = runner.predict(obs)
        
        # Display results
        print(f"\nStep {i + 1}:")
        print(f"  State: {obs['observation/state']}")
        print(f"  Camera inputs:")
        print(f"    - Top camera shape: {obs['observation/image_top'].shape}")
        print(f"    - Side camera shape: {obs['observation/image_side'].shape}")
        print(f"    - Wrist camera shape: {obs['observation/image_wrist'].shape}")
        print(f"  Predicted actions shape: {actions.shape}")
        print(f"  First action: {actions[0]}")
        print(f"    - Joints: {actions[0][:6]}")
        print(f"    - Gripper: {actions[0][6]}")
    
    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()