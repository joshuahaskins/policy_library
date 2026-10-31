"""Overhead camera framing, shared by both arena backends.

The overhead cameras used to carry hand-picked ``pos`` and ``fovy`` values,
which framed the course loosely enough that raising the render resolution just
grew the empty ground around it. The cause is that MuJoCo's ``fovy`` is the
*vertical* field of view and the horizontal extent is derived from the render
viewport's aspect ratio, so:

  * more pixels never changes how much world is in frame vertically, and
  * going from 4:3 to 16:9 makes it worse, by widening the horizontal extent
    while the course stays the same size.

So framing has to come from the arena's footprint, not from a number tuned by
eye on one course. Given a footprint this module returns the camera height that
fits it at a fixed field of view. Height rather than ``fovy`` is the free
variable on purpose: holding ``fovy`` constant gives every course the same
amount of perspective distortion, so a 60 m course and a 4.5 m one look like
the same camera rather than a fisheye and a telephoto.
"""

import math


# Vertical field of view, in degrees, for every overhead camera. Moderate on
# purpose: wide enough that the camera does not have to sit absurdly high over
# a long course, narrow enough that walls near the frame edge still read as
# vertical rather than splayed outwards.
OVERHEAD_FOVY = 45.0

# Clearance in metres added on all four sides of the arena footprint, so the
# walls are inside the frame rather than exactly on its edge.
OVERHEAD_MARGIN = 2.0

# The camera is baked into the MJCF at arena build time, which is before
# anything knows what resolution the run will render at. Framing for the
# narrowest aspect ratio in use is the safe direction: a wider viewport shows
# strictly more world horizontally, so the course can never be cropped -- it
# just leaves some margin at the sides at 16:9. Framing for 16:9 and then
# rendering 4:3 would cut the ends off the course.
NARROWEST_RENDER_ASPECT = 4.0 / 3.0


def overhead_height(
    x_extent: float,
    y_extent: float,
    aspect: float = NARROWEST_RENDER_ASPECT,
    margin: float = OVERHEAD_MARGIN,
    fovy: float = OVERHEAD_FOVY,
) -> float:
    """Camera height that frames an ``x_extent`` by ``y_extent`` footprint.

    Both extents are full spans in metres, not half-sizes, and describe the
    arena's bounding box in world x and y. The camera looks straight down with
    world +x along the image's horizontal axis, so ``x_extent`` is what the
    aspect ratio divides.
    """
    x_span = float(x_extent) + 2.0 * float(margin)
    y_span = float(y_extent) + 2.0 * float(margin)

    # Whichever of the two constraints needs more vertical field wins: a long
    # thin course is limited by its length, a short wide one by its width.
    vertical_span = max(y_span, x_span / float(aspect))

    return vertical_span / (2.0 * math.tan(math.radians(float(fovy)) / 2.0))
