from .ace_step_nodes import (
    NODE_CLASS_MAPPINGS as ACE_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as ACE_NODE_DISPLAY_NAME_MAPPINGS,
)
from .minimax_music_nodes import MiniMaxMusicCover, MiniMaxMusicGenerate

NODE_CLASS_MAPPINGS = {
    **ACE_NODE_CLASS_MAPPINGS,
    "MiniMaxMusicGenerate": MiniMaxMusicGenerate,
    "MiniMaxMusicCover": MiniMaxMusicCover,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    **ACE_NODE_DISPLAY_NAME_MAPPINGS,
    "MiniMaxMusicGenerate": "MiniMax Music Generation",
    "MiniMaxMusicCover": "MiniMax Music Cover",
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
