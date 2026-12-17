"""NaVIDA's published evaluator uses a 200-observation history window."""

REVISION = 'navida_history200_v2'
HISTORY_WINDOW = 200


def history_evidence(agent, observations):
    """Describe the released sampler without changing its images or sampling."""
    count = len(agent.rgb_list)
    first = observations - count
    previous = list(range(first, observations - 1))
    sampled = agent.uniform_sample_with_ends(previous, 8) if previous else [observations - 1]
    return dict(history_window=HISTORY_WINDOW, history_buffer_frames=count,
                model_frame_indices=sampled + [observations - 1])
