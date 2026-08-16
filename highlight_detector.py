"""
Automatic Highlight Detector
-----------------------------
Feed in a football match video, get short highlight clips back —
built around the idea that crowd noise / commentator excitement
spikes the audio loudness (RMS) right when something big happens.

Usage:
    python highlight_detector.py --video match.mp4

Optional flags:
    --output_dir highlights      folder to save clips in (default: highlights)
    --clip_before 5              seconds to keep BEFORE a peak (default: 5)
    --clip_after 10              seconds to keep AFTER a peak (default: 10)
    --sensitivity 1.5            how far above average loudness counts as
                                  a "spike", in standard deviations (default: 1.5)
    --min_gap 20                 minimum seconds between two detected highlights,
                                  so one big cheer doesn't get cut 5 times (default: 20)
"""

import argparse
import os

import numpy as np
import librosa
from scipy.signal import find_peaks
from moviepy import VideoFileClip


def extract_audio(video_path: str, audio_path: str = "temp_audio.wav") -> str:
    """Pull the audio track out of the video and save it as a wav file."""
    print(f"[1/5] Extracting audio from {video_path} ...")
    clip = VideoFileClip(video_path)
    clip.audio.write_audiofile(audio_path, logger=None)
    clip.close()
    return audio_path


def compute_loudness(audio_path: str, frame_length=2048, hop_length=512):
    """
    Compute RMS (root-mean-square) loudness of the audio over time.
    RMS is basically 'how loud is the audio right now' — crowd roars
    and commentator shouting both push this up.
    """
    print("[2/5] Computing loudness (RMS energy) ...")
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    return rms, times, sr


def detect_peaks(rms: np.ndarray, times: np.ndarray, sensitivity: float, min_gap: float, hop_length: int, sr: int):
    """
    Find the timestamps where loudness spikes well above the average.
    sensitivity = how many standard deviations above the mean counts
    as 'exciting'. Lower = more highlights (more false positives too).
    """
    print("[3/5] Detecting peaks ...")
    threshold = np.mean(rms) + sensitivity * np.std(rms)

    # convert min_gap (seconds) into a distance in frames
    frame_rate = sr / hop_length
    min_distance_frames = max(1, int(min_gap * frame_rate))

    peak_indices, _ = find_peaks(rms, height=threshold, distance=min_distance_frames)
    peak_times = times[peak_indices]
    print(f"      -> found {len(peak_times)} candidate highlight(s) "
          f"(threshold={threshold:.4f})")
    return peak_times


def cut_clips(video_path: str, peak_times, output_dir: str, clip_before: float, clip_after: float):
    """Cut a short clip around each detected peak."""
    print(f"[4/5] Cutting {len(peak_times)} clip(s) ...")
    os.makedirs(output_dir, exist_ok=True)
    video = VideoFileClip(video_path)
    duration = video.duration

    saved_paths = []
    for i, t in enumerate(peak_times, start=1):
        start = max(0, t - clip_before)
        end = min(duration, t + clip_after)
        if end - start < 1:
            continue

        out_path = os.path.join(output_dir, f"highlight_{i:02d}_{int(t)}s.mp4")
        subclip = video.subclipped(start, end) if hasattr(video, "subclipped") else video.subclip(start, end)
        subclip.write_videofile(out_path, logger=None)
        saved_paths.append(out_path)

    video.close()
    return saved_paths


def main():
    parser = argparse.ArgumentParser(description="Automatic football highlight detector")
    parser.add_argument("--video", required=True, help="Path to the match video file")
    parser.add_argument("--output_dir", default="highlights", help="Where to save highlight clips")
    parser.add_argument("--clip_before", type=float, default=5.0)
    parser.add_argument("--clip_after", type=float, default=10.0)
    parser.add_argument("--sensitivity", type=float, default=1.5)
    parser.add_argument("--min_gap", type=float, default=20.0)
    parser.add_argument("--keep_audio_file", action="store_true",
                         help="Don't delete the extracted temp_audio.wav")
    args = parser.parse_args()

    audio_path = extract_audio(args.video)
    rms, times, sr = compute_loudness(audio_path)
    peak_times = detect_peaks(rms, times, args.sensitivity, args.min_gap, hop_length=512, sr=sr)

    if len(peak_times) == 0:
        print("No highlights found. Try lowering --sensitivity (e.g. 1.0).")
    else:
        saved = cut_clips(args.video, peak_times, args.output_dir, args.clip_before, args.clip_after)
        print(f"[5/5] Done. Saved {len(saved)} clip(s) to '{args.output_dir}/'")

    if not args.keep_audio_file and os.path.exists(audio_path):
        os.remove(audio_path)


if __name__ == "__main__":
    main()
