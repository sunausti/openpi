"""
Inference server for SO-101 robot using OpenPI models.

This server loads a trained model and serves predictions via gRPC.
"""

import logging
from pathlib import Path

from openpi.server import server
from openpi.training import config as _config

logging.basicConfig(level=logging.INFO)


def main():
    """Run the inference server for SO-101."""
    
    # Load the configuration for SO-101
    # Options: "pi0_so101", "pi05_so101", "pi0_fast_so101"
    config_name = "pi0_so101"
    
    # Path to your trained checkpoint
    # Replace with your actual checkpoint path
    checkpoint_path = "./checkpoints/pi0_so101_finetune/final"
    
    # Load config
    train_config = _config.get_config(config_name)
    
    logging.info(f"Loading config: {config_name}")
    logging.info(f"Checkpoint path: {checkpoint_path}")
    
    # Start the server
    # The server will listen on port 50051 by default
    server.serve(
        config=train_config,
        checkpoint_dir=Path(checkpoint_path),
        port=50051,
        max_workers=10,
    )


if __name__ == "__main__":
    main()