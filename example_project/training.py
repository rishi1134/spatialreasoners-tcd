#!/usr/bin/env python3
import wandb
from pathlib import Path
import spatialreasoners as sr
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers.wandb import WandbLogger
from omegaconf import DictConfig, OmegaConf
from spatialreasoners.misc.local_logger import LocalLogger


@sr.config_main(config_path="example_project/configs", config_name="sdxl_fsc147")
def main(cfg):
    output_dir = Path("outputs")

    callbacks = []
    if cfg.wandb.activated:
        logger = WandbLogger(
            project=cfg.wandb.project,
            mode=cfg.wandb.mode,
            log_model=False,
            save_dir=output_dir,
            config=cfg,
            entity=cfg.wandb.entity
        )
        callbacks.append(LearningRateMonitor("step", True))
    else:
        logger = LocalLogger(output_dir=output_dir)
    
    # Set up checkpointing.
    checkpoint_dir = output_dir / "checkpoints"
    if cfg.mode == "train" and cfg.checkpointing.save:
        # Always checkpoint and continue from last state
        callbacks.append(
            ModelCheckpoint(
                checkpoint_dir,
                save_last=True,
                save_top_k=1,
                every_n_train_steps=cfg.checkpointing.every_n_train_steps,
                save_on_train_epoch_end=False
            )
        )
    if cfg.checkpointing.every_n_train_steps_persistently is not None:
        # For safety checkpoint top-k w.r.t. total loss
        callbacks.append(
            ModelCheckpoint(
                checkpoint_dir,
                save_last=False,
                save_top_k=-1,
                every_n_train_steps=cfg.checkpointing.every_n_train_steps_persistently,
                save_on_train_epoch_end=False
            )
        )
    if cfg.checkpointing.save_top_k is not None:
        # For safety checkpoint top-k w.r.t. total loss
        callbacks.append(
            ModelCheckpoint(
                checkpoint_dir,
                filename="epoch={epoch}-step={step}-loss={loss/total:.4f}",
                monitor="loss/total",
                save_last=False,
                save_top_k=cfg.checkpointing.save_top_k,
                auto_insert_metric_name=False,
                every_n_train_steps=cfg.checkpointing.every_n_train_steps,
                save_on_train_epoch_end=False
            )
        )

    # Create components from the loaded config
    lightning_module = sr.create_lightning_module(cfg, num_classes=147)
    data_module = sr.create_data_module(cfg)
    trainer = sr.create_trainer(cfg, callbacks=callbacks, logger=logger)

    # Train with validation sampling
    trainer.fit(lightning_module, datamodule=data_module)

if __name__ == "__main__":
    main()
