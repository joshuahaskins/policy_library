"""Goal-grid locomotion environments built on dm_control."""

import os
import warnings

# dm_control's CMU mocap initializer uses older protobuf descriptor paths.
# The pure-Python backend avoids upb descriptor compatibility issues such as:
# "'google._upb._message.FieldDescriptor' object has no attribute 'label'".
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

# dm_control's named-index helper assigns to ``ndarray.shape`` in place, which
# NumPy 2.5 deprecated in favor of ``np.reshape``. The call is correct and the
# fix belongs upstream in dm_control, but it fires on nearly every indexed
# observation access and buries real output. Matched on the exact message so
# that other deprecations still surface.
warnings.filterwarnings(
    "ignore",
    message=r"Setting the shape on a NumPy array has been deprecated",
    category=DeprecationWarning,
)

__version__ = "0.1.0"
