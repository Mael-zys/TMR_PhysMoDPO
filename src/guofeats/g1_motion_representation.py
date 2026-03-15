import numpy as np


G1_JOINT_NAMES = [
    "pelvis",
    "head",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "left_rubber_hand",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
    "right_rubber_hand",
]


def _normalize_vec2(vec2, eps=1e-8, fallback=(0.0, 1.0)):
    norm = np.linalg.norm(vec2, axis=-1, keepdims=True)
    out = vec2 / np.maximum(norm, eps)
    invalid = (norm[..., 0] <= eps) | ~np.isfinite(norm[..., 0])
    if np.any(invalid):
        out[invalid] = np.asarray(fallback, dtype=vec2.dtype)
    return out


def _estimate_forward_xy(positions, face_joint_indx, eps=1e-8):
    r_hip, l_hip, sdr_r, sdr_l = face_joint_indx
    across = (
        positions[:, r_hip, :2]
        - positions[:, l_hip, :2]
        + positions[:, sdr_r, :2]
        - positions[:, sdr_l, :2]
    )
    # z-up: forward = z_axis x across = [-across_y, across_x]
    forward = np.stack((-across[:, 1], across[:, 0]), axis=-1)
    across_norm = np.linalg.norm(across, axis=-1)
    valid = across_norm > eps
    forward = _normalize_vec2(forward, eps=eps)

    root_delta = positions[1:, 0, :2] - positions[:-1, 0, :2]
    if len(root_delta) > 0:
        traj_forward = _normalize_vec2(root_delta, eps=eps)
        traj_forward = np.concatenate([traj_forward[:1], traj_forward], axis=0)
        invalid = ~valid
        if np.any(invalid):
            forward[invalid] = traj_forward[invalid]

    return _normalize_vec2(forward, eps=eps)


def _angle_to_target(forward_xy, target_xy=(0.0, 1.0)):
    target_xy = np.asarray(target_xy, dtype=forward_xy.dtype)
    target_xy = target_xy / np.maximum(np.linalg.norm(target_xy), 1e-8)
    dot = np.clip(np.sum(forward_xy * target_xy[None, :], axis=-1), -1.0, 1.0)
    det = forward_xy[:, 0] * target_xy[1] - forward_xy[:, 1] * target_xy[0]
    return np.arctan2(det, dot)


def _rotate_xy_by_angles(xy, angles):
    c = np.cos(angles)
    s = np.sin(angles)
    x = xy[..., 0]
    y = xy[..., 1]
    x_new = c * x - s * y
    y_new = s * x + c * y
    return np.stack([x_new, y_new], axis=-1)


def _rotate_positions_z(positions, angles):
    rotated = positions.copy()
    c = np.cos(angles)[:, None]
    s = np.sin(angles)[:, None]
    # Use copies to avoid aliasing when writing rotated[..., 0] first.
    x = rotated[..., 0].copy()
    y = rotated[..., 1].copy()
    rotated[..., 0] = c * x - s * y
    rotated[..., 1] = s * x + c * y
    return rotated


def _angle_diff(a, b):
    # Wrapped angle difference in [-pi, pi].
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def _foot_detect(positions, fid_l, fid_r, thres):
    velfactor = np.array([thres, thres], dtype=np.float32)

    feet_l_x = (positions[1:, fid_l, 0] - positions[:-1, fid_l, 0]) ** 2
    feet_l_y = (positions[1:, fid_l, 1] - positions[:-1, fid_l, 1]) ** 2
    feet_l_z = (positions[1:, fid_l, 2] - positions[:-1, fid_l, 2]) ** 2
    feet_l = ((feet_l_x + feet_l_y + feet_l_z) < velfactor).astype(np.float32)

    feet_r_x = (positions[1:, fid_r, 0] - positions[:-1, fid_r, 0]) ** 2
    feet_r_y = (positions[1:, fid_r, 1] - positions[:-1, fid_r, 1]) ** 2
    feet_r_z = (positions[1:, fid_r, 2] - positions[:-1, fid_r, 2]) ** 2
    feet_r = ((feet_r_x + feet_r_y + feet_r_z) < velfactor).astype(np.float32)

    return feet_l, feet_r


def _process_g1_file(positions, feet_thre, fid_l, fid_r):
    # Put on floor (G1 data in this repo uses z-up).
    floor_height = positions[:, :, 2].min()
    positions[:, :, 2] -= floor_height

    # Root initial translation to origin in the ground plane.
    root_pos_init = positions[0, 0]
    positions[:, :, 0] -= root_pos_init[0]
    positions[:, :, 1] -= root_pos_init[1]

    # Align initial facing direction to canonical +y on the ground plane.
    face_joint_indx = [8, 2, 25, 17]
    forward_init = _estimate_forward_xy(positions[:1], face_joint_indx)[0:1]
    init_yaw = _angle_to_target(forward_init)[0]
    positions = _rotate_positions_z(
        positions, np.full(len(positions), init_yaw, dtype=positions.dtype)
    )

    # Remove per-frame root yaw so local features are orientation-invariant.
    forward_xy = _estimate_forward_xy(positions, face_joint_indx)
    root_yaw = _angle_to_target(forward_xy)

    # Root feature with angular velocity:
    # [root_ang_vel_z, root_vel_x_local, root_vel_y_local, root_height_z]
    root_ang_vel = _angle_diff(root_yaw[1:], root_yaw[:-1])[:, None]
    root = positions[:, 0]
    root_vel_xy = root[1:, :2] - root[:-1, :2]
    root_vel_xy = _rotate_xy_by_angles(root_vel_xy, root_yaw[1:])
    root_height = root[:-1, 2:3]
    root_data = np.concatenate([root_ang_vel, root_vel_xy, root_height], axis=-1)

    # Local positions (translation + root-yaw invariant).
    local_positions = positions.copy()
    local_positions[..., 0] -= positions[:, 0:1, 0]
    local_positions[..., 1] -= positions[:, 0:1, 1]
    local_positions = _rotate_positions_z(local_positions, root_yaw)
    ric_data = local_positions[:, 1:].reshape(len(local_positions), -1)

    # Joint velocity in root-local frame.
    global_vel = positions[1:] - positions[:-1]
    local_vel = _rotate_positions_z(global_vel, root_yaw[:-1]).reshape(len(global_vel), -1)

    feet_l, feet_r = _foot_detect(positions, fid_l, fid_r, feet_thre)

    data = root_data
    data = np.concatenate([data, ric_data[:-1]], axis=-1)
    data = np.concatenate([data, local_vel], axis=-1)
    data = np.concatenate([data, feet_l, feet_r], axis=-1)
    return data.astype(np.float32)


def _get_joints_to_guofeats():
    joints_num = len(G1_JOINT_NAMES)
    fid_r, fid_l = [12, 13], [6, 7]

    def transform(source_data):
        source_data = np.asarray(source_data, dtype=np.float32)
        if source_data.ndim != 3 or source_data.shape[-1] != 3:
            raise ValueError(
                f"Expected source_data shape (T, J, 3), got {source_data.shape}"
            )
        if source_data.shape[0] < 2:
            raise ValueError("G1 guofeats needs at least 2 frames")
        if source_data.shape[1] < joints_num:
            raise ValueError(
                f"Expected at least {joints_num} joints, got {source_data.shape[1]}"
            )

        data = _process_g1_file(source_data[:, :joints_num].copy(), 0.002, fid_l, fid_r)
        if np.isnan(data).any() or np.isinf(data).any():
            raise ValueError("NaN/Inf found in G1 guofeats")
        return data

    return transform


joints_to_guofeats = _get_joints_to_guofeats()

__all__ = ["joints_to_guofeats"]
