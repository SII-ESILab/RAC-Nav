def native_frame_due(mode, count, step, interval):
    return count == 1 or (mode == 'debug' and step % interval == 0)
