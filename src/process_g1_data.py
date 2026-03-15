import numpy as np
import os
import sys
import torch
import argparse
from pathlib import Path
from tqdm import tqdm
import orjson  # loading faster than json
import json


DEFAULT_FACE_JOINT_IDX = (8, 2, 25, 17)  # (r_hip, l_hip, r_shoulder, l_shoulder)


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


def _align_initial_yaw(joints, face_joint_idx=[8, 2, 25, 17], target_axis="x", eps=1e-8):
    """
    Rotate all joints around z so the initial heading is canonical.
    Heading is estimated from hips/shoulders at frame 0, with root-trajectory fallback.
    """
    T = joints.shape[0]
    if T == 0:
        return joints

    heading_xy = None
    if face_joint_idx is not None:
        r_hip, l_hip, r_shoulder, l_shoulder = face_joint_idx
        J = joints.shape[1]
        if all(0 <= idx < J for idx in face_joint_idx):
            across = (
                joints[0, r_hip, :2] - joints[0, l_hip, :2]
                + joints[0, r_shoulder, :2] - joints[0, l_shoulder, :2]
            )
            across_norm = np.linalg.norm(across)
            if across_norm > eps:
                # heading is perpendicular to left-right across direction
                heading_xy = np.array([-across[1], across[0]], dtype=joints.dtype)

    # fallback: initial root trajectory direction
    if heading_xy is None and T > 1:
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

    # signed angle from heading to target in xy plane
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
    parser = argparse.ArgumentParser(description='output root dir for evaluation')
    parser.add_argument('--data_root_dir', type=str, 
                        default='datasets/motions/g1_proto',
                        help='Root directory for DPO inference results')
    parser.add_argument('--annotations_dir', type=str, 
                        default='datasets/annotations/humanml3d',
                        help='Directory containing the annotations for evaluation')
    parser.add_argument('--motion_output', type=str, 
                        default='datasets/motions/g1_feats',
                        help='Directory containing the output motion files')
    parser.add_argument('--split_output', type=str, 
                        default='datasets/annotations/g1/splits',
                        help='Directory containing the output split files')
    parser.add_argument(
        '--joints_process_mode',
        type=str,
        default='legacy',
        choices=['legacy', 'translation_local', 'velocity_local', 'guofeats'],
        help=(
            "How to process joints before saving. "
            "'legacy': keep original normalized joints (T,J,3); "
            "'translation_local': [root translation(3), local positions((J-1)*3)]; "
            "'velocity_local': [root vel_xy + root z(3), local positions((J-1)*3)]; "
            "'guofeats': G1 Guo-style motion features from src.guofeats.g1_joints_to_guofeats."
        ),
    )
    parser.add_argument(
        '--align_init_yaw',
        action='store_true',
        help='If set, rotate each motion to a canonical initial heading before feature extraction.',
    )
    parser.add_argument(
        '--face_joint_idx',
        type=str,
        default=','.join(str(i) for i in DEFAULT_FACE_JOINT_IDX),
        help=(
            "Four joint indices used to estimate heading at frame 0 as "
            "r_hip,l_hip,r_shoulder,l_shoulder (e.g. '2,1,17,16')."
        ),
    )
    parser.add_argument(
        '--heading_target_axis',
        type=str,
        default='y',
        choices=['x', 'y'],
        help='Target axis for canonical heading direction in the horizontal plane.',
    )

    return parser.parse_args()

def load_annotations(path, name="annotations.json"):
    json_path = os.path.join(path, name)
    with open(json_path, "rb") as ff:
        return orjson.loads(ff.read())
    
def process_joints(joints, mode, align_init_yaw=False, face_joint_idx=None, heading_target_axis="x"):
    joints = joints.copy()
    joints[:, :, 0] -= joints[0:1, 0:1, 0]  # initialize root x to 0
    joints[:, :, 1] -= joints[0:1, 0:1, 1]  # initialize root y to 0
    joints[:, :, 2] -= joints[:, :, 2].min()  # initialize floor z to 0

    if mode == 'guofeats':
        try:
            from src.guofeats import g1_joints_to_guofeats
        except ModuleNotFoundError:
            from guofeats import g1_joints_to_guofeats
        return g1_joints_to_guofeats(joints.copy())

    if align_init_yaw:
        joints = _align_initial_yaw(
            joints,
            face_joint_idx=face_joint_idx,
            target_axis=heading_target_axis,
        )

    if mode == 'legacy':
        return joints

    translation = joints[:, 0, :]  # (T, 3)
    local_positions = joints[:, 1:, :] - translation[:, None, :]  # (T, J-1, 3)
    local_positions = local_positions.reshape(joints.shape[0], -1)  # (T, (J-1)*3)

    if mode == 'translation_local':
        return np.concatenate([translation, local_positions], axis=-1)

    if mode == 'velocity_local':
        translation_feat = np.zeros_like(translation)
        translation_feat[1:, :2] = translation[1:, :2] - translation[:-1, :2]
        translation_feat[:, 2] = translation[:, 2]
        return np.concatenate([translation_feat, local_positions], axis=-1)

    raise ValueError(f'Unsupported joints process mode: {mode}')


def process_g1_data(
    data_root_dir,
    annotations_dir,
    motion_output,
    split_output,
    joints_process_mode,
    align_init_yaw=False,
    face_joint_idx=None,
    heading_target_axis="x",
):
    annotations = load_annotations(annotations_dir)
    # process annotations to get the mapping from motion file names to their corresponding annotation info
    path_to_idx = {}
    for idx, ann in annotations.items():
        path = ann['path']
        path = path.split('/')[1:]  # remove file extension
        path = '_'.join(path)
        path = path.replace('/', '_')  # replace '/' with '_'
        path = path.replace(' ', '_')  # remove file extension
        path_to_idx[path] = idx

    test_val_set = set()
    split_list = ['test', 'val', 'train']
    os.makedirs(split_output, exist_ok=True)
    for split in split_list:
        # fps 30
        train = torch.load(os.path.join(data_root_dir, f"amass_g1_{split}.pt"),map_location='cpu')

        joints_train = train['gts'].numpy()  # (T, J, 3)
        motion_files_train = train['motion_files']  # list of motion file names
        motion_num_frames_train = train['motion_num_frames']  # list of frame counts for each motion
        length_starts_train = train['length_starts']  # list of start indices for each motion in the concatenated joints

        new_id_list = []
        for motion_file, num_frames, length_start in zip(motion_files_train, motion_num_frames_train, length_starts_train):
            # get the corresponding annotation info
            path = motion_file.split('retargeted_g1_proto/')[1].replace('_keypoints_retargeted.motion', '')  # remove file extension
            if path not in path_to_idx:
                print(f"Warning: {path} not found in annotations")
                continue

            idx = path_to_idx[path]

            ann = annotations[idx]
            save_path = os.path.join(motion_output, f"{ann['path']}.npy")
            save_folder = os.path.dirname(save_path)
            os.makedirs(save_folder, exist_ok=True)

            # get the joints for this motion file
            joints = joints_train[length_start:length_start+num_frames]  # (num_frames, J, 3)
            try:
                joints = process_joints(
                    joints,
                    joints_process_mode,
                    align_init_yaw=align_init_yaw,
                    face_joint_idx=face_joint_idx,
                    heading_target_axis=heading_target_axis,
                )
            except (IndexError, ValueError):
                # Guo features need at least 2 frames (velocity/contact terms).
                if joints_process_mode == "guofeats" and len(joints) == 1:
                    continue
                raise

            np.save(save_path, joints)
            if split in ['test', 'val']:
                test_val_set.add(idx)
            else:
                if idx in test_val_set:
                    continue  # skip training samples that are also in test/val
            new_id_list.append(idx)
            
        print(f"Processed {len(new_id_list)} motion files for {split} split")
        # save the new id list for this split
        new_split_file_path = os.path.join(split_output, split + ".txt")
        # if not os.path.exists(new_split_file_path):
        with open(new_split_file_path, "w") as f:
            for idx in new_id_list:
                f.write(f"{idx}\n")
        print(f"Saved new split file with {len(new_id_list)} ids to {new_split_file_path}")


if __name__ == "__main__":
    args = parse_args()
    face_joint_idx = _parse_face_joint_idx(args.face_joint_idx)
    process_g1_data(
        args.data_root_dir,
        args.annotations_dir,
        args.motion_output,
        args.split_output,
        args.joints_process_mode,
        args.align_init_yaw,
        face_joint_idx,
        args.heading_target_axis,
    )
    
