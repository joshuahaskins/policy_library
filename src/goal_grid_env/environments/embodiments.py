"""Walker embodiment selection.

The rest of the project refers to walkers through stable string names. This
module maps those names onto dm_control walker classes so scripts can switch
between humanoid and ant bodies without knowing the underlying constructor.
"""

from enum import Enum

from dm_control.locomotion.walkers import ant
from dm_control.locomotion.walkers import cmu_humanoid


class Embodiment(str, Enum):
    HUMANOID = "humanoid"
    CMU_HUMANOID = "cmu_humanoid"
    ANT = "ant"


def make_walker_initializer(config=None):
    initializer_name = getattr(config, "walker_initializer", "upright")

    if initializer_name in (None, "upright"):
        return None

    if initializer_name == "mocap":
        _patch_protobuf_field_descriptor_compatibility()

        from dm_control.locomotion.walkers.initializers.mocap import (
            CMUMocapInitializer,
        )

        return CMUMocapInitializer(
            mocap_key=getattr(config, "mocap_key", "CMU_077_02"),
            version=getattr(config, "mocap_version", "2019"),
        )

    raise ValueError(
        f"Unsupported walker initializer: {initializer_name}. "
        "Supported initializers: upright, mocap."
    )


def _patch_protobuf_field_descriptor_compatibility():
    """Restore ``FieldDescriptor.label`` for dm_control's mocap loader.

    Newer protobuf runtimes store the value as ``_label``, while dm_control's
    CMU mocap loader still reads ``field.label``. The setter is required because
    some protobuf versions assign ``self.label`` while constructing generated
    descriptors; a read-only property would break that import path.
    """
    from google.protobuf import descriptor

    field_descriptor = descriptor.FieldDescriptor

    if hasattr(field_descriptor, "label"):
        return

    def get_label(field):
        return field._label

    def set_label(field, value):
        field._label = value

    field_descriptor.label = property(get_label, set_label)


def make_humanoid_walker(config=None, observable_options=None):
    initializer = make_walker_initializer(config)
    model_version = getattr(config, "walker_model_version", None)

    if model_version == "2020":
        walker_cls = getattr(
            cmu_humanoid,
            "CMUHumanoidPositionControlledV2020",
            cmu_humanoid.CMUHumanoidPositionControlled,
        )
    else:
        walker_cls = cmu_humanoid.CMUHumanoidPositionControlled

    kwargs = {}

    if initializer is not None:
        kwargs["initializer"] = initializer

    if observable_options is not None:
        kwargs["observable_options"] = observable_options

    try:
        return walker_cls(**kwargs)
    except TypeError:
        kwargs.pop("observable_options", None)
        return walker_cls(**kwargs)


def make_walker(embodiment: Embodiment, config=None):
    match embodiment:
        case Embodiment.HUMANOID | Embodiment.CMU_HUMANOID:
            return make_humanoid_walker(config)

        case Embodiment.ANT:
            return ant.Ant()

        case _:
            raise ValueError(
                f"Unsupported embodiment: {embodiment}. "
                f"Supported embodiments: {[item.value for item in Embodiment]}"
            )
