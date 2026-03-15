from .g1_motion_representation import joints_to_guofeats as g1_joints_to_guofeats  # noqa
from .h1_motion_representation import joints_to_guofeats as h1_joints_to_guofeats  # noqa

try:
    from .motion_representation import joints_to_guofeats, guofeats_to_joints  # noqa
except Exception:  # pragma: no cover
    joints_to_guofeats = None
    guofeats_to_joints = None
