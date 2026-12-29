"""Convert a rendered clip to H.264 when OpenCV falls back to MPEG-4 Part 2."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def browser_video(video, codec):
    """Return the browser-ready bytes, or the original bytes and a playback warning."""
    if codec == 'avc1':
        return video, codec, None

    executable = shutil.which('ffmpeg')
    if executable is None:
        return video, codec, 'Install FFmpeg with libx264 to play the rendered clip here.'

    with TemporaryDirectory(prefix='football_video_') as directory:
        source = Path(directory) / 'source.mp4'
        target = Path(directory) / 'browser.mp4'
        try:
            source.write_bytes(video)
            subprocess.run(
                [executable, '-nostdin', '-loglevel', 'error', '-i', str(source), '-an',
                 '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-pix_fmt', 'yuv420p',
                 '-movflags', '+faststart', str(target)],
                check=True, capture_output=True, timeout=90,
            )
            converted = target.read_bytes()
            if not converted:
                raise OSError('FFmpeg produced an empty MP4')
        except (OSError, subprocess.SubprocessError):
            return video, codec, 'Could not convert the rendered clip to H.264. Download it to play locally.'
    return converted, 'avc1', None
