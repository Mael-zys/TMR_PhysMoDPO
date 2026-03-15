import os
import codecs as cs
import orjson  # loading faster than json
import json

import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm

from .collate import collate_text_motion


def read_split(path, split):
    split_file = os.path.join(path, "splits", split + ".txt")
    id_list = []
    with cs.open(split_file, "r") as f:
        for line in f.readlines():
            id_list.append(line.strip())
    return id_list


def load_annotations(path, name="annotations.json"):
    json_path = os.path.join(path, name)
    with open(json_path, "rb") as ff:
        return orjson.loads(ff.read())


class TextMotionDataset(Dataset):
    def __init__(
        self,
        path: str,
        motion_loader,
        text_to_sent_emb,
        text_to_token_emb,
        split: str = "train",
        min_seconds: float = 2.0,
        max_seconds: float = 10.0,
        train_random_drop_max_frames: int = 4,
        train_random_shift_max_frames: int = 4,
        preload: bool = True,
        tiny: bool = False,
    ):
        if tiny:
            split = split + "_tiny"

        self.collate_fn = collate_text_motion
        self.split = split
        self.keyids = read_split(path, split)

        self.text_to_sent_emb = text_to_sent_emb
        self.text_to_token_emb = text_to_token_emb
        self.motion_loader = motion_loader

        self.min_seconds = min_seconds
        self.max_seconds = max_seconds
        self.train_random_drop_max_frames = max(0, int(train_random_drop_max_frames))
        self.train_random_shift_max_frames = max(0, int(train_random_shift_max_frames))

        # remove too short or too long annotations
        self.annotations = load_annotations(path)

        # filter annotations (min/max)
        # but not for the test set
        # otherwise it is not fair for everyone
        if "test" not in split:
            self.annotations = self.filter_annotations(self.annotations)

        self.is_training = split == "train"
        self.keyids = [keyid for keyid in self.keyids if keyid in self.annotations]
        self.nfeats = self.motion_loader.nfeats

        if preload:
            for _ in tqdm(self, desc="Preloading the dataset"):
                continue

    def __len__(self):
        return len(self.keyids)

    def __getitem__(self, index):
        keyid = self.keyids[index]
        return self.load_keyid(keyid)

    def load_keyid(self, keyid):
        annotations = self.annotations[keyid]

        # Take the first one for testing/validation
        # Otherwise take a random one
        index = 0
        if self.is_training:
            index = np.random.randint(len(annotations["annotations"]))
        annotation = annotations["annotations"][index]

        text = annotation["text"]
        text_x_dict = self.text_to_token_emb(text)
        motion_x_dict = self.motion_loader(
            path=annotations["path"],
            start=annotation["start"],
            end=annotation["end"],
        )
        motion_x_dict = self.augment_train_motion(motion_x_dict)

        sent_emb = self.text_to_sent_emb(text)

        output = {
            "motion_x_dict": motion_x_dict,
            "text_x_dict": text_x_dict,
            "text": text,
            "keyid": keyid,
            "sent_emb": sent_emb,
        }
        return output

    def augment_train_motion(self, motion_x_dict):
        if not self.is_training:
            return motion_x_dict

        motion = motion_x_dict["x"]
        length = motion_x_dict["length"]
        if length <= 1:
            return motion_x_dict

        max_drop = min(self.train_random_drop_max_frames, length - 1)
        drop_frames = int(np.random.randint(0, max_drop + 1))
        target_length = length - drop_frames
        if target_length <= 0:
            return motion_x_dict

        max_offset = min(self.train_random_shift_max_frames, length - target_length)
        start_offset = 0
        if max_offset > 0:
            start_offset = int(np.random.randint(0, max_offset + 1))

        motion = motion[start_offset : start_offset + target_length]
        return {"x": motion, "length": len(motion)}

    def filter_annotations(self, annotations):
        filtered_annotations = {}
        for key, val in annotations.items():
            annots = val.get("annotations", [])
            path = val.get("path")
            filtered_annots = []
            for annot in annots:
                duration = annot["end"] - annot["start"]
                if self.max_seconds >= duration >= self.min_seconds:
                    # Some annotations can point past the available motion.
                    # Keep only non-empty slices to avoid zero-length samples.
                    try:
                        motion_x_dict = self.motion_loader(
                            path=path,
                            start=annot["start"],
                            end=annot["end"],
                        )
                    except Exception:
                        continue
                    if motion_x_dict["length"] > 0:
                        filtered_annots.append(annot)

            if filtered_annots:
                val_out = {k: v for k, v in val.items() if k != "annotations"}
                val_out["annotations"] = filtered_annots
                filtered_annotations[key] = val_out

        return filtered_annotations


def write_json(data, path):
    with open(path, "w") as ff:
        ff.write(json.dumps(data, indent=4))
