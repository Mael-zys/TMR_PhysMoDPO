import argparse
import json
import os
import re

import numpy as np
import orjson
from tqdm import tqdm


DEFAULT_H1_JOBLIB_PATH = (
    "~/FRoM-W1/H-ACT/Human2Humanoid/legged_gym/output/body_pos/"
    "amass_phc_filtered_h1_gt_body_pos.joblib"
)
DEFAULT_FACE_JOINT_IDX = (8, 3, 16, 12)  # (r_hip_pitch, l_hip_pitch, r_shoulder, l_shoulder)


def _parse_face_joint_idx(s):
    if s is None:
        return None
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(
            "face_joint_idx must contain exactly 4 comma-separated indices: "
            "r_hip,l_hip,r_shoulder,l_shoulder"
        )
    return tuple(int(p) for p in parts)


def _align_initial_yaw(joints, face_joint_idx=(8, 3, 16, 12), target_axis="x", eps=1e-8):
    """
    Rotate all joints around z so the initial heading is canonical.
    Heading is estimated from hips/shoulders at frame 0, with root-trajectory fallback.
    """
    t = joints.shape[0]
    if t == 0:
        return joints

    heading_xy = None
    if face_joint_idx is not None:
        r_hip, l_hip, r_shoulder, l_shoulder = face_joint_idx
        j = joints.shape[1]
        if all(0 <= idx < j for idx in face_joint_idx):
            across = (
                joints[0, r_hip, :2] - joints[0, l_hip, :2]
                + joints[0, r_shoulder, :2] - joints[0, l_shoulder, :2]
            )
            across_norm = np.linalg.norm(across)
            if across_norm > eps:
                heading_xy = np.array([-across[1], across[0]], dtype=joints.dtype)

    if heading_xy is None and t > 1:
        root_delta = joints[1:, 0, :2] - joints[:-1, 0, :2]
        window = min(10, root_delta.shape[0])
        traj_dir = root_delta[:window].mean(axis=0)
        if np.linalg.norm(traj_dir) > eps:
            heading_xy = traj_dir.astype(joints.dtype, copy=False)

    if heading_xy is None or np.linalg.norm(heading_xy) <= eps:
        return joints

    heading_xy = heading_xy / np.linalg.norm(heading_xy)
    if target_axis == "x":
        target_xy = np.array([1.0, 0.0], dtype=joints.dtype)
    elif target_axis == "y":
        target_xy = np.array([0.0, 1.0], dtype=joints.dtype)
    else:
        raise ValueError(f"Unsupported target_axis: {target_axis}")

    dot = np.clip(np.dot(heading_xy, target_xy), -1.0, 1.0)
    det = heading_xy[0] * target_xy[1] - heading_xy[1] * target_xy[0]
    angle = np.arctan2(det, dot)
    c, s = np.cos(angle), np.sin(angle)

    x = joints[..., 0].copy()
    y = joints[..., 1].copy()
    joints[..., 0] = c * x - s * y
    joints[..., 1] = s * x + c * y
    return joints


def parse_args():
    parser = argparse.ArgumentParser(description="Process H1 body_pos joblib into TMR inputs.")
    parser.add_argument(
        "--h1_joblib_path",
        type=str,
        default=DEFAULT_H1_JOBLIB_PATH,
        help="Path to H1 body_pos joblib export.",
    )
    parser.add_argument(
        "--source_annotations_dir",
        type=str,
        default="datasets/annotations/humanml3d",
        help="Directory containing source annotations.json and source split txt files.",
    )
    parser.add_argument(
        "--annotations_output",
        type=str,
        default="datasets/annotations/h1",
        help="Output directory for H1 annotations.json.",
    )
    parser.add_argument(
        "--motion_output",
        type=str,
        default="datasets/motions/h1_feats",
        help="Output directory containing motion .npy files.",
    )
    parser.add_argument(
        "--split_output",
        type=str,
        default="",
        help="Output directory for split txt files. Default: <annotations_output>/splits",
    )
    parser.add_argument(
        "--split_source_dir",
        type=str,
        default="",
        help="Source split dir. Default: <source_annotations_dir>/splits",
    )
    parser.add_argument(
        "--joints_process_mode",
        type=str,
        default="legacy",
        choices=["legacy", "translation_local", "velocity_local", "guofeats"],
        help=(
            "How to process joints before saving. "
            "'legacy': keep normalized joints (T,J,3); "
            "'translation_local': [root translation(3), local positions((J-1)*3)]; "
            "'velocity_local': [root vel_xy + root z(3), local positions((J-1)*3)]; "
            "'guofeats': H1 Guo-style features from src.guofeats.h1_joints_to_guofeats."
        ),
    )
    parser.add_argument(
        "--align_init_yaw",
        action="store_true",
        help="Rotate each motion to a canonical initial heading before feature extraction.",
    )
    parser.add_argument(
        "--face_joint_idx",
        type=str,
        default=",".join(str(i) for i in DEFAULT_FACE_JOINT_IDX),
        help="Heading joints as r_hip,l_hip,r_shoulder,l_shoulder.",
    )
    parser.add_argument(
        "--heading_target_axis",
        type=str,
        default="y",
        choices=["x", "y"],
        help="Target axis for canonical heading direction in the horizontal plane.",
    )
    parser.add_argument(
        "--skip_unmatched",
        dest="skip_unmatched",
        action="store_true",
        help="Skip motions that cannot be matched to source annotations (default).",
    )
    parser.add_argument(
        "--no_skip_unmatched",
        dest="skip_unmatched",
        action="store_false",
        help="Keep unmatched motions with synthetic annotations.",
    )
    parser.add_argument(
        "--link_text_embeddings",
        dest="link_text_embeddings",
        action="store_true",
        help="Symlink token/sent embedding folders from source annotation dir (default).",
    )
    parser.add_argument(
        "--no_link_text_embeddings",
        dest="link_text_embeddings",
        action="store_false",
        help="Do not create text embedding symlinks.",
    )
    parser.add_argument(
        "--max_motions",
        type=int,
        default=0,
        help="Only process the first N motions for quick debugging (0 means all).",
    )
    parser.set_defaults(skip_unmatched=True, link_text_embeddings=True)
    return parser.parse_args()


def load_annotations(path, name="annotations.json"):
    json_path = os.path.join(path, name)
    with open(json_path, "rb") as ff:
        return orjson.loads(ff.read())


def read_split(path, split):
    split_file = os.path.join(path, split + ".txt")
    ids = []
    with open(split_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(line)
    return ids


def _string_variants(text):
    variants = {
        text,
        text.replace("/", "_"),
        text.replace(" ", "_"),
        text.replace("-", "_"),
        text.replace("/", "_").replace(" ", "_"),
        text.replace("/", "_").replace("-", "_"),
        text.replace("/", "_").replace(" ", "_").replace("-", "_"),
    }
    out = set()
    for v in variants:
        out.add(v)
        out.add(re.sub(r"_+", "_", v))
    return out


def _normalized_key(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _build_annotation_lookup(source_annotations):
    exact = {}
    normalized = {}
    ambiguous_normalized = set()

    for idx, ann in source_annotations.items():
        path = ann["path"]
        variants = _string_variants(path)
        variants.update(_string_variants(path.replace("/", "_")))
        for key in variants:
            exact.setdefault(key, idx)

            norm_key = _normalized_key(key)
            if norm_key in normalized and normalized[norm_key] != idx:
                ambiguous_normalized.add(norm_key)
            else:
                normalized[norm_key] = idx

    for key in ambiguous_normalized:
        normalized.pop(key, None)

    return exact, normalized


def _key_to_annotation_id(key, lookup_exact, lookup_normalized):
    base_key = re.sub(r"^\d+-", "", key)
    for candidate in _string_variants(base_key):
        idx = lookup_exact.get(candidate)
        if idx is not None:
            return idx

    for candidate in _string_variants(base_key):
        idx = lookup_normalized.get(_normalized_key(candidate))
        if idx is not None:
            return idx
    return None


def _copy_and_clip_annotations(ann, duration):
    clipped = []
    for item in ann.get("annotations", []):
        start = max(0.0, float(item["start"]))
        end = min(float(duration), float(item["end"]))
        if end <= start:
            continue
        new_item = dict(item)
        new_item["start"] = float(start)
        new_item["end"] = float(end)
        clipped.append(new_item)

    if not clipped:
        return None

    new_ann = {k: v for k, v in ann.items() if k != "annotations"}
    new_ann["duration"] = float(duration)
    new_ann["annotations"] = clipped
    return new_ann


def process_joints(joints, mode, align_init_yaw=False, face_joint_idx=None, heading_target_axis="x"):
    joints = joints.copy()
    joints[:, :, 0] -= joints[0:1, 0:1, 0]
    joints[:, :, 1] -= joints[0:1, 0:1, 1]
    joints[:, :, 2] -= joints[:, :, 2].min()

    if mode == "guofeats":
        try:
            from src.guofeats import h1_joints_to_guofeats
        except ModuleNotFoundError:
            from guofeats import h1_joints_to_guofeats
        return h1_joints_to_guofeats(joints.copy())

    if align_init_yaw:
        joints = _align_initial_yaw(
            joints,
            face_joint_idx=face_joint_idx,
            target_axis=heading_target_axis,
        )

    if mode == "legacy":
        return joints

    translation = joints[:, 0, :]
    local_positions = joints[:, 1:, :] - translation[:, None, :]
    local_positions = local_positions.reshape(joints.shape[0], -1)

    if mode == "translation_local":
        return np.concatenate([translation, local_positions], axis=-1)

    if mode == "velocity_local":
        translation_feat = np.zeros_like(translation)
        translation_feat[1:, :2] = translation[1:, :2] - translation[:-1, :2]
        translation_feat[:, 2] = translation[:, 2]
        return np.concatenate([translation_feat, local_positions], axis=-1)

    raise ValueError(f"Unsupported joints process mode: {mode}")


def _write_json(data, path):
    with open(path, "w") as ff:
        ff.write(json.dumps(data, indent=4))


def _safe_symlink(src, dst):
    if not os.path.exists(src):
        return
    if os.path.islink(dst):
        if os.path.realpath(dst) == os.path.realpath(src):
            return
        os.remove(dst)
    elif os.path.exists(dst):
        return
    os.symlink(os.path.abspath(src), dst)


def process_h1_data(
    h1_joblib_path,
    source_annotations_dir,
    annotations_output,
    motion_output,
    split_output,
    split_source_dir,
    joints_process_mode,
    align_init_yaw=False,
    face_joint_idx=None,
    heading_target_axis="x",
    skip_unmatched=True,
    link_text_embeddings=True,
    max_motions=0,
):
    import joblib

    source_annotations = load_annotations(source_annotations_dir)
    lookup_exact, lookup_normalized = _build_annotation_lookup(source_annotations)

    split_source_dir = split_source_dir or os.path.join(source_annotations_dir, "splits")
    source_splits = {
        "train": set(read_split(split_source_dir, "train")),
        "val": set(read_split(split_source_dir, "val")),
        "test": set(read_split(split_source_dir, "test")),
    }

    h1_joblib_path = os.path.expanduser(h1_joblib_path)
    payload = joblib.load(h1_joblib_path)
    keys = payload["keys"]
    fps = np.asarray(payload["fps"], dtype=np.float32)
    num_frames = np.asarray(payload["num_frames"], dtype=np.int32)
    body_pos = payload["body_pos"]

    n_items = len(keys)
    if not (len(fps) == len(num_frames) == len(body_pos) == n_items):
        raise ValueError(
            "Inconsistent joblib lengths: "
            f"keys={len(keys)}, fps={len(fps)}, num_frames={len(num_frames)}, body_pos={len(body_pos)}"
        )

    split_output = split_output or os.path.join(annotations_output, "splits")
    os.makedirs(annotations_output, exist_ok=True)
    os.makedirs(split_output, exist_ok=True)
    os.makedirs(motion_output, exist_ok=True)

    split_ids = {"train": [], "val": [], "test": []}
    annotations_out = {}
    used_motion_paths = set()

    limit = n_items if max_motions <= 0 else min(n_items, int(max_motions))

    stats = {
        "total": limit,
        "matched": 0,
        "saved": 0,
        "unmatched": 0,
        "skipped_empty_annotations": 0,
        "skipped_duplicate_path": 0,
        "skipped_bad_motion": 0,
    }

    for i in tqdm(range(limit), desc="Processing H1 motions"):
        key = keys[i]
        ann_idx = _key_to_annotation_id(key, lookup_exact, lookup_normalized)
        source_ann = None
        if ann_idx is not None:
            source_ann = source_annotations[ann_idx]
            stats["matched"] += 1
        elif skip_unmatched:
            stats["unmatched"] += 1
            continue

        joints = np.asarray(body_pos[i], dtype=np.float32)
        if joints.ndim != 3 or joints.shape[-1] != 3:
            stats["skipped_bad_motion"] += 1
            continue

        seq_fps = float(fps[i])
        if seq_fps <= 1e-6:
            stats["skipped_bad_motion"] += 1
            continue
        duration = float(num_frames[i]) / seq_fps

        if source_ann is not None:
            out_ann = _copy_and_clip_annotations(source_ann, duration)
            if out_ann is None:
                stats["skipped_empty_annotations"] += 1
                continue
            out_idx = ann_idx
        else:
            out_idx = f"h1_{i:06d}"
            out_ann = {
                "path": f"h1_unmatched/{out_idx}",
                "duration": duration,
                "annotations": [
                    {
                        "seg_id": f"{out_idx}_0",
                        "text": re.sub(r"^\d+-", "", key).replace("_", " "),
                        "start": 0.0,
                        "end": duration,
                    }
                ],
            }

        motion_rel_path = out_ann["path"]
        if motion_rel_path in used_motion_paths:
            stats["skipped_duplicate_path"] += 1
            continue

        try:
            joints_feat = process_joints(
                joints,
                joints_process_mode,
                align_init_yaw=align_init_yaw,
                face_joint_idx=face_joint_idx,
                heading_target_axis=heading_target_axis,
            )
        except (IndexError, ValueError):
            if joints_process_mode == "guofeats" and len(joints) < 2:
                stats["skipped_bad_motion"] += 1
                continue
            raise

        save_path = os.path.join(motion_output, f"{motion_rel_path}.npy")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, joints_feat)

        annotations_out[out_idx] = out_ann
        used_motion_paths.add(motion_rel_path)
        stats["saved"] += 1

        if out_idx in source_splits["test"]:
            split_ids["test"].append(out_idx)
        elif out_idx in source_splits["val"]:
            split_ids["val"].append(out_idx)
        else:
            split_ids["train"].append(out_idx)

    annotations_json = os.path.join(annotations_output, "annotations.json")
    _write_json(annotations_out, annotations_json)

    for split in ["train", "val", "test"]:
        split_path = os.path.join(split_output, f"{split}.txt")
        with open(split_path, "w") as f:
            for idx in split_ids[split]:
                f.write(f"{idx}\n")

    if link_text_embeddings:
        _safe_symlink(
            os.path.join(source_annotations_dir, "token_embeddings"),
            os.path.join(annotations_output, "token_embeddings"),
        )
        _safe_symlink(
            os.path.join(source_annotations_dir, "sent_embeddings"),
            os.path.join(annotations_output, "sent_embeddings"),
        )

    print("H1 data processing done.")
    for key, val in stats.items():
        print(f"  {key}: {val}")
    print(
        "  split sizes: "
        f"train={len(split_ids['train'])}, val={len(split_ids['val'])}, test={len(split_ids['test'])}"
    )
    print(f"  annotations: {annotations_json}")
    print(f"  motion_output: {motion_output}")
    print(f"  split_output: {split_output}")


if __name__ == "__main__":
    args = parse_args()
    face_joint_idx = _parse_face_joint_idx(args.face_joint_idx)
    process_h1_data(
        h1_joblib_path=args.h1_joblib_path,
        source_annotations_dir=args.source_annotations_dir,
        annotations_output=args.annotations_output,
        motion_output=args.motion_output,
        split_output=args.split_output,
        split_source_dir=args.split_source_dir,
        joints_process_mode=args.joints_process_mode,
        align_init_yaw=args.align_init_yaw,
        face_joint_idx=face_joint_idx,
        heading_target_axis=args.heading_target_axis,
        skip_unmatched=args.skip_unmatched,
        link_text_embeddings=args.link_text_embeddings,
        max_motions=args.max_motions,
    )
