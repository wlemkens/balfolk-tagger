"""Audio loading + chopping tracks into fixed-length overlapping clips.

The chop logic is pure numpy so it is testable without any audio library.
Loading is lazy-imported (soundfile, then librosa) so this module imports fine
in environments where only numpy is present.
"""
from __future__ import annotations

import numpy as np


def load_audio(path: str, sr: int = 32000) -> np.ndarray:
    """Load `path` as mono float32 at `sr` Hz. Returns a 1-D array in [-1, 1]."""
    try:
        import soundfile as sf
        wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)  # to mono
        if file_sr != sr:
            import librosa
            wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
        return wav.astype(np.float32)
    except Exception:
        # soundfile can't read all mp3s on every platform; librosa (audioread) is the fallback.
        import librosa
        wav, _ = librosa.load(path, sr=sr, mono=True)
        return wav.astype(np.float32)


def track_duration(path: str) -> float:
    """Seconds, without decoding the whole file."""
    try:
        import soundfile as sf
        info = sf.info(path)
        return info.frames / info.samplerate
    except Exception:
        import librosa
        return float(librosa.get_duration(path=path))


def clip_start_times(duration_s: float, clip_s: float = 20.0, hop_s: float = 10.0,
                     min_fill: float = 0.5) -> list[float]:
    """Clip start times on the same grid as chop_clips (short track -> one clip at 0)."""
    if duration_s <= clip_s:
        return [0.0]
    starts, t = [], 0.0
    while t + clip_s <= duration_s + 1e-6:
        starts.append(round(t, 3))
        t += hop_s
    tail = duration_s - clip_s
    if starts and tail - starts[-1] >= min_fill * hop_s:
        starts.append(round(tail, 3))
    return starts


def load_clip(path: str, start_s: float, clip_s: float = 20.0, sr: int = 32000) -> np.ndarray:
    """Decode ONLY [start_s, start_s+clip_s] (bounded memory), mono, resampled, zero-padded."""
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True, offset=start_s, duration=clip_s)
    n = int(round(clip_s * sr))
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y[:n].astype(np.float32)


def chop_clips(wav: np.ndarray, sr: int, clip_s: float = 20.0,
               hop_s: float = 10.0, min_fill: float = 0.5) -> np.ndarray:
    """Split a waveform into overlapping clips of `clip_s` seconds.

    Returns an array of shape (n_clips, clip_len). Tracks shorter than one clip
    yield a single zero-padded clip. The trailing partial clip is kept only if
    it is at least `min_fill` of a full clip (else dropped, since it's already
    covered by the previous hop).
    """
    clip_len = int(round(clip_s * sr))
    hop_len = int(round(hop_s * sr))
    if clip_len <= 0 or hop_len <= 0:
        raise ValueError("clip_s and hop_s must be positive")

    n = len(wav)
    if n <= clip_len:
        out = np.zeros(clip_len, dtype=np.float32)
        out[:n] = wav
        return out[None, :]

    starts = list(range(0, n - clip_len + 1, hop_len))
    # Keep a final clip covering the tail if the last full clip left a big remainder.
    tail_start = n - clip_len
    if tail_start - starts[-1] >= min_fill * hop_len:
        starts.append(tail_start)

    return np.stack([wav[s:s + clip_len] for s in starts]).astype(np.float32)


def _selfcheck() -> None:
    sr = 32000
    # 55s tone -> with 20s clips / 10s hop: starts at 0,10,20,30 (=+20s ends at 50<=55),
    # plus tail clip at 35s. Expect 5 clips.
    wav = np.sin(np.linspace(0, 1000, 55 * sr)).astype(np.float32)
    clips = chop_clips(wav, sr, clip_s=20, hop_s=10)
    assert clips.shape == (5, 20 * sr), clips.shape
    assert not np.isnan(clips).any()

    # Short track -> single zero-padded clip of full length.
    short = np.ones(3 * sr, dtype=np.float32)
    c = chop_clips(short, sr, clip_s=20, hop_s=10)
    assert c.shape == (1, 20 * sr), c.shape
    assert c[0, :3 * sr].all() and not c[0, 3 * sr:].any()
    print("audio.py self-check OK")


if __name__ == "__main__":
    _selfcheck()
