"""Run the Streamlit analysis pipelines on local presentation inputs and save their outputs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sports_analyzer.browser_video import browser_video


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read_photo(path):
    """Use the same RGB upload decoder and BGR conversion as the Photo page."""
    from sports_analyzer.image_io import decode_image
    from sports_analyzer.picture_pipeline import to_bgr

    return to_bgr(decode_image(path.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip', type=Path, required=True)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--start', type=float, default=0.0)
    parser.add_argument('--seconds', type=int, default=4)
    args = parser.parse_args()
    for path in (args.clip, args.image):
        if path is not None and not path.is_file():
            parser.error(f'Input file does not exist: {path}')

    from sports_analyzer.clip_pipeline import analyse_clip, clip_limits, load_clip_pipeline

    limits = clip_limits(ROOT)
    if not 2 <= args.seconds <= limits['max_seconds']:
        parser.error(f'Choose between 2 and {limits["max_seconds"]} seconds.')
    if args.clip.stat().st_size > limits['max_mib'] * 1024 * 1024:
        parser.error(f'The clip exceeds the app upload limit of {limits["max_mib"]} MiB.')

    now = datetime.now(timezone.utc)
    output_root = ROOT / 'outputs' / 'demo'
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=now.strftime('%Y%m%dT%H%M%SZ-'), dir=output_root))
    print(f'Rehearsal outputs: {output}', flush=True)

    if args.image is not None:
        from sports_analyzer.picture_pipeline import analyse_picture, load_pipeline, rows_csv, slide_png

        photo = read_photo(args.image)
        image = analyse_picture(load_pipeline(ROOT, device='cpu'), photo, args.image.name)
        (output / 'suggestions.png').write_bytes(slide_png(image['slide']))
        (output / 'players.csv').write_bytes(rows_csv(image['rows']))
        if image['distances'] is not None:
            for key in ('photo', 'ground'):
                (output / f'football-{key}-distances.png').write_bytes(image['distances'][key])
            pairs = sum(row['Nearest opponent'] is not None for row in image['distances']['rows'])
            print(f'Player distances: {pairs} players with a nearest opponent.')
        else:
            print('Player distances unavailable. Try a wider photo.')
        print(f'Image: {len(image["rows"])} player rows in {image["seconds"]["total"]:.2f} s', flush=True)

    last_message = None

    def progress(fraction, message):
        nonlocal last_message
        if message != last_message:
            print(f'{fraction:.0%} {message}', flush=True)
            last_message = message

    result = analyse_clip(load_clip_pipeline(ROOT, device='cpu'), args.clip, start=args.start,
                          seconds=args.seconds, progress=progress)
    video, codec, warning = browser_video(result.pop('video'), result['codec'])
    if not video or not result['players'] or not result['moments']:
        raise ValueError('Clip rehearsal did not produce video, players and moments.')
    video_path = output / 'suggestions.mp4'
    video_path.write_bytes(video)
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened() or not capture.read()[0]:
            raise ValueError('The rendered video could not be decoded.')
    finally:
        capture.release()
    result.update(codec=codec, playback_warning=warning)
    (output / 'clip-summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    git = lambda *args: subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    manifest = dict(
        created=now.isoformat(), commit=git('rev-parse', 'HEAD'),
        dirty=bool(git('status', '--porcelain')), device='cpu',
        start=args.start, seconds=args.seconds, clip_sha256=sha256(args.clip),
        image_sha256=sha256(args.image) if args.image is not None else None,
        files={path.name: sha256(path) for path in output.iterdir()},
    )
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Clip: {len(result["players"])} player tags, {result["frames"]} rendered frames, codec {codec}.')
    print(f'Clip analysis and rendering: {result["seconds"]["total"]:.2f} s before browser conversion.')
    if result['possession'] is not None:
        print(f'Possession coverage: {result["possession"]["coverage"]:.1%}')
    if warning:
        print(warning)
    print(f'Rehearsal complete: {output}')


if __name__ == '__main__':
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Rehearsal failed: {exc}')
