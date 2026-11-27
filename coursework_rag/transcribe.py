"""Transcribe course videos locally with faster-whisper; no audio leaves the host."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from .corpus import write_atomic


CUE = re.compile(r"(?m)^\d{2}:\d{2}:\d{2}\.\d{3} --> (\d{2}):(\d{2}):(\d{2}\.\d{3})\n")

def stamp(seconds):
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}.{ms:03}"


def cursor(partial):
    if not partial.is_file():
        return 0.0, 0
    text = partial.read_text(encoding="utf-8")
    if not text.startswith("WEBVTT"):
        raise ValueError(f"Invalid partial caption file: {partial.name}")
    matches = CUE.findall(text)
    if not matches:
        return 0.0, 0
    h, m, s = matches[-1]
    return int(h) * 3600 + int(m) * 60 + float(s), len(matches)


def transcribe_video(model, video, partial, language):
    from faster_whisper.audio import decode_audio

    rate = 16_000
    audio = decode_audio(str(video), sampling_rate=rate)
    duration = len(audio) / rate
    offset, count = cursor(partial)
    origin = max(0.0, offset - 0.7)
    languages = set()
    with partial.open("a" if offset else "w", encoding="utf-8", newline="\n") as out:
        if not offset:
            out.write("WEBVTT\n\n")
        while origin < duration:
            boundary = min(origin + 180, duration)
            clip = audio[round(origin * rate):round(min(boundary + 1, duration) * rate)]
            segments, info = model.transcribe(clip, language=language, beam_size=1,
                                              vad_filter=True, condition_on_previous_text=False)
            if info.language:
                languages.add(info.language)
            for segment in segments:
                start = origin + segment.start
                end = min(origin + segment.end, duration)
                text = segment.text.strip().replace("-->", "→")
                if not text or end <= offset + 0.05 or start >= boundary:
                    continue
                start = max(start, offset)
                if end <= start:
                    continue
                out.write(f"{stamp(start)} --> {stamp(end)}\n{text}\n\n")
                offset = end
                count += 1
            out.flush()
            print(f"  {stamp(boundary)} / {stamp(duration)}, {count} cues", flush=True)
            origin = boundary
    return count, duration, sorted(languages)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=Path('../z.zip'))
    p.add_argument('--manifest', type=Path, default=Path('data/course_manifest.json'))
    p.add_argument('--output', type=Path, default=Path('runtime/captions'))
    p.add_argument('--model', default='tiny')
    p.add_argument('--device', default='cpu')
    p.add_argument('--compute-type', default='int8')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--language', default=None)
    p.add_argument('--member', action='append', help='Transcribe only these exact video member paths')
    args = p.parse_args()
    from faster_whisper import WhisperModel
    args.output.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.manifest.read_text(encoding='utf-8'))
    videos = [s for s in data['sources'] if s['path'].lower().endswith('.mp4') and (not args.member or s['path'] in args.member)]
    if args.member and len(videos) != len(set(args.member)):
        raise SystemExit('One or more requested members are absent from the course manifest')
    manifest_path = args.output / 'manifest.json'
    existing = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {'sources': []}
    done = {s['video_path']: s for s in existing['sources'] if (args.output / s['path']).is_file()}
    if all(s['path'] in done for s in videos):
        print('All videos already transcribed.', flush=True)
        return
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type, cpu_threads=args.threads)
    with zipfile.ZipFile(args.archive) as archive:
        for source in videos:
            member = source['path']
            if member in done:
                continue
            name = Path(member).stem + '.vtt'
            print(f'Transcribing {member}', flush=True)
            with tempfile.TemporaryDirectory(prefix='course-asr-') as tmp:
                video = Path(tmp) / 'input.mp4'
                with archive.open(member) as src, video.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                partial = args.output / (name + '.partial')
                count, duration, languages = transcribe_video(model, video, partial, args.language)
                if not count:
                    partial.unlink()
                    raise RuntimeError(f'No speech detected in {member}')
                os.replace(partial, args.output / name)
            done[member] = {'path': name, 'course_id': source['course_id'], 'role': 'transcript', 'title': Path(member).stem,
                            'topic': source.get('topic', ''), 'video_path': member, 'origin': 'automatic_audio_transcription',
                            'model': args.model, 'cue_count': count, 'duration_seconds': round(duration, 3), 'languages': languages}
            write_atomic(manifest_path, json.dumps({'sources': list(done.values())}, ensure_ascii=False, indent=2) + '\n')
            print(f'Completed {member}: {count} cues, languages={languages}', flush=True)


if __name__ == '__main__':
    main()
