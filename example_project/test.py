from pathlib import Path
import spatialreasoners as sr
from spatialreasoners.misc.local_logger import LocalLogger

import src  # This imports and registers all spiral components 

@sr.config_main(config_path="example_project/configs", config_name="sdxl_fsc147")
def demo_spiral_testing(cfg):
    assert cfg.mode == "test", "This script is only for testing"
    
    output_dir = Path("outputs")
    logger = LocalLogger(output_dir=output_dir)

    # Create components from the loaded config
    lightning_module = sr.create_lightning_module(cfg, num_classes=147)
    data_module = sr.create_data_module(cfg)
    trainer = sr.create_trainer(cfg, logger=logger)
    
    checkpoint_path = cfg.checkpointing.load
    assert checkpoint_path is not None, "Checkpoint path is not set"
    
    print("✅ Components created successfully!")
    print()
    
    print("🎯 Starting testing with custom control...")
    trainer.test(lightning_module, datamodule=data_module, ckpt_path=checkpoint_path)
    
    print("🎉 Testing complete!")


if __name__ == "__main__":
    demo_spiral_testing() 