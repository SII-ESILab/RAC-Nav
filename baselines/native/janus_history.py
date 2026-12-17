"""Released JanusVLN history means eight past frames plus the current frame."""
import numpy as np


REVISION = 'janus_history8_current_v2'


def frame_indices(frame_count, history_count=8):
    if frame_count<1:
        raise ValueError('JanusVLN needs the current observation')
    history_length=frame_count-1
    if history_length<=history_count:
        return list(range(frame_count))
    return np.linspace(0,history_length,history_count+1,dtype=int).tolist()
