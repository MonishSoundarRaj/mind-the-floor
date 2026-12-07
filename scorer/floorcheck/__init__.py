"""floorcheck: how much of a temporal video benchmark is solvable without the video.

score       score a model's grounding predictions: official mIoU / R@k, the content-free floor, floor-normalised
            mIoU, length-free cIoU, length error and length-calibrated mIoU, with video-bootstrap intervals
grounding   blind floors, predicted floor, blind-solvable split, headroom above the floor
boundaries  GEBD scoring with no-video floors and a human reference
"""

__version__ = "0.2.0"

from . import boundaries, grounding, score

__all__ = ["grounding", "score", "boundaries", "__version__"]
