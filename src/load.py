import os
import re
from omegaconf import DictConfig
import logging
import hydra

from src.config import read_config

logger = logging.getLogger(__name__)


def _version_index(name):
    match = re.fullmatch(r"version_(\d+)", name)
    if match is None:
        return None
    return int(match.group(1))


def resolve_ckpt_path(run_dir, ckpt_name="last"):
    ckpt_filename = f"{ckpt_name}.ckpt"

    # Backward compatible layout:
    #   run_dir/logs/checkpoints/*.ckpt
    legacy_path = os.path.join(run_dir, "logs", "checkpoints", ckpt_filename)
    if os.path.isfile(legacy_path):
        return legacy_path

    # Lightning TensorBoard layout:
    #   run_dir/logs/version_x/checkpoints/*.ckpt
    logs_dir = os.path.join(run_dir, "logs")
    candidates = []
    if os.path.isdir(logs_dir):
        for dirname in os.listdir(logs_dir):
            version_dir = os.path.join(logs_dir, dirname)
            if not os.path.isdir(version_dir):
                continue

            ckpt_path = os.path.join(version_dir, "checkpoints", ckpt_filename)
            if not os.path.isfile(ckpt_path):
                continue

            idx = _version_index(dirname)
            mtime = os.path.getmtime(ckpt_path)
            candidates.append((idx, mtime, ckpt_path))

    if candidates:
        numeric = [x for x in candidates if x[0] is not None]
        if numeric:
            # Prefer highest version_N; tie-break by checkpoint mtime.
            numeric.sort(key=lambda x: (x[0], x[1]))
            chosen = numeric[-1][2]
        else:
            # Fallback to latest modified checkpoint when folder naming is custom.
            candidates.sort(key=lambda x: x[1])
            chosen = candidates[-1][2]
        logger.info(f"Resolved checkpoint path: {chosen}")
        return chosen

    raise FileNotFoundError(
        f"Cannot find checkpoint '{ckpt_filename}' under '{run_dir}/logs'. "
        "Tried both 'logs/checkpoints' and 'logs/version_*/checkpoints'."
    )


# split the lightning checkpoint into
# seperate state_dict modules for faster loading
def extract_ckpt(run_dir, ckpt_name="last"):
    import torch

    ckpt_path = resolve_ckpt_path(run_dir, ckpt_name=ckpt_name)

    extracted_path = os.path.join(run_dir, f"{ckpt_name}_weights")
    os.makedirs(extracted_path, exist_ok=True)

    new_path_template = os.path.join(extracted_path, "{}.pt")
    ckpt_dict = torch.load(ckpt_path)
    state_dict = ckpt_dict["state_dict"]
    module_names = list(set([x.split(".")[0] for x in state_dict.keys()]))

    # should be ['motion_encoder', 'text_encoder', 'motion_decoder'] for example
    for module_name in module_names:
        path = new_path_template.format(module_name)
        sub_state_dict = {
            ".".join(x.split(".")[1:]): y.cpu()
            for x, y in state_dict.items()
            if x.split(".")[0] == module_name
        }
        torch.save(sub_state_dict, path)


def load_model(run_dir, **params):
    # Load last config
    cfg = read_config(run_dir)
    cfg.run_dir = run_dir
    return load_model_from_cfg(cfg, **params)


def load_model_from_cfg(cfg, ckpt_name="last", device="cpu", eval_mode=True):
    import src.prepare  # noqa
    import torch

    run_dir = cfg.run_dir
    model = hydra.utils.instantiate(cfg.model)

    # Loading modules one by one
    # motion_encoder / text_encoder / text_decoder
    pt_path = os.path.join(run_dir, f"{ckpt_name}_weights")

    if not os.path.exists(pt_path):
        logger.info("The extracted model is not found. Split into submodules..")
        extract_ckpt(run_dir, ckpt_name)

    for fname in os.listdir(pt_path):
        module_name, ext = os.path.splitext(fname)

        if ext != ".pt":
            continue

        module = getattr(model, module_name, None)
        if module is None:
            continue

        module_path = os.path.join(pt_path, fname)
        state_dict = torch.load(module_path)
        module.load_state_dict(state_dict)
        logger.info(f"    {module_name} loaded")

    logger.info("Loading previous checkpoint done")
    model = model.to(device)
    logger.info(f"Put the model on {device}")
    if eval_mode:
        model = model.eval()
        logger.info("Put the model in eval mode")
    return model


@hydra.main(version_base=None, config_path="../configs", config_name="load_model")
def hydra_load_model(cfg: DictConfig) -> None:
    run_dir = cfg.run_dir
    ckpt_name = cfg.ckpt
    device = cfg.device
    eval_mode = cfg.eval_mode
    return load_model(run_dir, ckpt_name, device, eval_mode)


if __name__ == "__main__":
    hydra_load_model()
