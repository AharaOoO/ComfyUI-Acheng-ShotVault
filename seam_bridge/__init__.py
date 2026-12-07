from .clip_merge_node import AchengFuzzPuppyClipMerge
from .seam_bridge import AchengSeamBridge

NODE_CLASS_MAPPINGS = {
    "AchengSeamBridge": AchengSeamBridge,
    "AchengFuzzPuppyClipMerge": AchengFuzzPuppyClipMerge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AchengSeamBridge": "Acheng Seam Bridge · 接缝修复",
    "AchengFuzzPuppyClipMerge": "Acheng FuzzPuppy Clip Merge · 视频无缝合并",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
