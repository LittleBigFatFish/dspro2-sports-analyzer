"""IO and visualization for native, original-frame YOLO depth maps."""
import cv2
import numpy as np

from .image_io import decode_image


def frames(path, start, stride, limit):
    if path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
        if start:
            raise ValueError('Still images have only frame index 0')
        image = decode_image(path.read_bytes())
        yield 0, None, cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        return
    stream = cv2.VideoCapture(str(path))
    try:
        if not stream.isOpened():
            raise ValueError(f'Cannot open video: {path}')
        fps = stream.get(cv2.CAP_PROP_FPS)
        frame_count = stream.get(cv2.CAP_PROP_FRAME_COUNT)
        index, emitted = 0, 0
        while emitted < limit:
            ok, frame = stream.read()
            if not ok:
                if emitted == 0 or (frame_count > 0 and index < frame_count):
                    raise ValueError(f'Video decode stopped at frame {index}')
                break
            if index >= start and (index - start) % stride == 0:
                # This is nominal time at the reported FPS, not container PTS.
                yield index, index / fps if np.isfinite(fps) and fps > 0 else None, frame
                emitted += 1
            index += 1
    finally:
        stream.release()


def depth_map(result, frame_shape):
    layer = getattr(result, 'depth', None)
    if layer is None:
        raise ValueError('Model returned no depth map')
    depth = layer.data.detach().cpu().numpy()
    if depth.shape != frame_shape[:2] or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError(f'Expected floating-point depth aligned to {frame_shape[:2]}, got {depth.shape}/{depth.dtype}')
    return depth


def visualize(depth, frame):
    """Scale valid pixels for display only. Invalid pixels are black."""
    valid = np.isfinite(depth) & (depth > 0)
    count = int(valid.sum())
    if not count:
        return None, None, {'valid_pixels': 0, 'scale_2p_98p': None}
    low, high = map(float, np.percentile(depth[valid], [2, 98]))
    scaled = np.zeros(depth.shape, dtype=np.uint8)
    if high > low:
        scaled[valid] = np.clip((depth[valid] - low) / (high - low), 0, 1) * 255
    colour = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(frame, .55, colour, .45, 0)
    colour[~valid] = overlay[~valid] = 0
    return colour, overlay, {'valid_pixels': count, 'scale_2p_98p': [low, high]}
