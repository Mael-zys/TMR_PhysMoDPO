import logging
import inspect
import hydra
from omegaconf import DictConfig, open_dict
from hydra.utils import instantiate
from src.config import read_config, save_config

logger = logging.getLogger(__name__)


def _normalize_trainer_cfg_for_pl(trainer_cfg: DictConfig, ckpt: str = None):
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint

    trainer_params = inspect.signature(pl.Trainer.__init__).parameters
    ckpt_params = inspect.signature(ModelCheckpoint.__init__).parameters

    with open_dict(trainer_cfg):
        # pytorch_lightning<1.4 uses `gpus` instead of `devices`.
        if "devices" in trainer_cfg and "devices" not in trainer_params:
            devices = trainer_cfg.pop("devices")
            accelerator = str(trainer_cfg.get("accelerator", "")).lower()
            if accelerator in {"gpu", "cuda"}:
                trainer_cfg.pop("accelerator", None)
                trainer_cfg["gpus"] = devices
            elif accelerator == "cpu":
                trainer_cfg.pop("accelerator", None)
                if isinstance(devices, int) and devices > 1:
                    trainer_cfg["num_processes"] = devices

        callbacks = trainer_cfg.get("callbacks")
        if callbacks is None:
            return

        # Map ModelCheckpoint frequency args across Lightning versions.
        for callback in callbacks:
            target = str(callback.get("_target_", ""))
            if not target.endswith("ModelCheckpoint"):
                continue

            with open_dict(callback):
                if "every_n_epochs" in callback and "every_n_epochs" not in ckpt_params:
                    callback["every_n_val_epochs"] = callback.pop("every_n_epochs")
                elif (
                    "every_n_val_epochs" in callback
                    and "every_n_val_epochs" not in ckpt_params
                ):
                    callback["every_n_epochs"] = callback.pop("every_n_val_epochs")

        # pytorch_lightning<1.5 resumes via Trainer(resume_from_checkpoint=...).
        if ckpt is not None and "ckpt_path" not in trainer_params:
            if "resume_from_checkpoint" in trainer_params:
                trainer_cfg["resume_from_checkpoint"] = ckpt


@hydra.main(config_path="configs", config_name="train", version_base="1.3")
def train(cfg: DictConfig):
    # Resuming if needed
    ckpt = None
    if cfg.resume_dir is not None:
        assert cfg.ckpt is not None
        ckpt = cfg.ckpt
        cfg = read_config(cfg.resume_dir)
        logger.info("Resuming training")
        logger.info(f"The config is loaded from: \n{cfg.resume_dir}")
    else:
        config_path = save_config(cfg)
        logger.info("Training script")
        logger.info(f"The config can be found here: \n{config_path}")

    import src.prepare  # noqa
    import pytorch_lightning as pl

    pl.seed_everything(cfg.seed)

    logger.info("Loading the dataloaders")
    train_dataset = instantiate(cfg.data, split="train")
    val_dataset = instantiate(cfg.data, split="val")

    train_dataloader = instantiate(
        cfg.dataloader,
        dataset=train_dataset,
        collate_fn=train_dataset.collate_fn,
        shuffle=True,
    )

    val_dataloader = instantiate(
        cfg.dataloader,
        dataset=val_dataset,
        collate_fn=val_dataset.collate_fn,
        shuffle=False,
    )

    logger.info("Loading the model")
    model = instantiate(cfg.model)

    logger.info("Training")
    _normalize_trainer_cfg_for_pl(cfg.trainer, ckpt)
    trainer = instantiate(cfg.trainer)
    fit_kwargs = {}
    if "ckpt_path" in inspect.signature(trainer.fit).parameters:
        fit_kwargs["ckpt_path"] = ckpt
    trainer.fit(model, train_dataloader, val_dataloader, **fit_kwargs)


if __name__ == "__main__":
    train()
