"""Per-clip features = pretrained deep embedding (timbre/style) + a rhythm/meter
block. Balfolk dances are defined largely by meter and tempo, so the rhythm block
is deliberately rich and targeted at duple-vs-triple feel and bar length.

The two blocks are cached SEPARATELY (data/cache/emb, data/cache/rhythm), each
keyed by its own version. Embeddings come from the GPU and are cheap; the rhythm
block is CPU-bound and slow — separating them means iterating on rhythm features
only recomputes the rhythm half, not the PANNs embeddings.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from audio import chop_clips, load_audio

SR = 32000       # PANNs CNN14 expects 32 kHz mono.
MERT_SR = 24000  # MERT-v1-95M expects 24 kHz mono.
ONSET_HOP = 512  # frames for the onset envelope; used in beat-period math below.
EMB_VERSION = 1
MERT_VERSION = 1     # separate cache; music-pretrained backbone (beats PANNs on Wals/Mazurka).
RHYTHM_VERSION = 4   # bump to invalidate ONLY the rhythm cache.

# Fixed BPM grid the tempo-salience curve is resampled onto (tempo-comparable across clips).
_BPM_GRID = np.linspace(30, 300, 48)
# Beat multiples at which we sample onset autocorrelation. Peaks at 3 vs 4 vs 5 reveal
# bar length -> separates Wals (3/4) from Wals in 5 (5/4) from Scottish (4/4).
_BEAT_MULTIPLES = np.arange(0.5, 8.01, 0.5)

_backbone = None  # lazily-created singleton (loading the checkpoint is expensive).


def _get_backbone(device: str | None = None):
    global _backbone
    if _backbone is None:
        import torch
        from panns_inference import AudioTagging
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        _backbone = AudioTagging(checkpoint_path=None, device=device)
    return _backbone


_mert = None  # (model, processor) singleton


def _get_mert(device: str | None = None):
    global _mert
    if _mert is None:
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).to(device).eval()
        proc = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
        _mert = (model, proc)
    return _mert


def _mert_embed(clips: np.ndarray, device: str | None = None, batch: int = 8) -> np.ndarray:
    """MERT embedding per clip (clips at MERT_SR) -> (n_clips, 768), mean over layers + time.
    Reduces over time PER LAYER (never materializes the (13,b,T,768) stack — that OOMs the GPU),
    in small batches, freeing each batch. Mathematically identical to mean over layers+time."""
    import torch
    model, proc = _get_mert(device)
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(clips), batch):
        chunk = [c for c in clips[i:i + batch]]
        inp = proc(chunk, sampling_rate=MERT_SR, return_tensors="pt")
        with torch.no_grad():
            o = model(inp["input_values"].to(dev), output_hidden_states=True)
            emb = torch.stack([h.mean(dim=1) for h in o.hidden_states]).mean(dim=0)  # (b,768)
        out.append(emb.cpu().numpy())
        del o, emb
    return np.concatenate(out).astype(np.float32)


def _embed(clips: np.ndarray, device: str | None = None) -> np.ndarray:
    """PANNs CNN14 embedding per clip -> (n_clips, 2048)."""
    at = _get_backbone(device)
    _, emb = at.inference(clips)  # panns_inference batches internally
    return np.asarray(emb, dtype=np.float32)


def _rhythm(clip: np.ndarray, sr: int = SR) -> np.ndarray:
    """Tempo/meter descriptors for one clip (~85 dims), no deep net needed.

    Blocks: onset stats + log-tempo + pulse clarity; a BPM-binned tempo-salience
    curve (where rhythmic energy sits); tempogram_ratio (duple vs triple feel);
    and onset autocorrelation at beat multiples (bar length / meter).
    """
    import librosa
    onset = librosa.onset.onset_strength(y=clip, sr=sr, hop_length=ONSET_HOP)
    tempo = float(np.atleast_1d(
        librosa.feature.tempo(onset_envelope=onset, sr=sr, hop_length=ONSET_HOP))[0])
    tempo = max(tempo, 1.0)

    # Tempo-salience curve: autocorrelation tempogram averaged over time, mapped to a
    # fixed BPM grid. librosa's tempo_frequencies gives the BPM of each tempogram bin.
    tg = librosa.feature.tempogram(onset_envelope=onset, sr=sr, hop_length=ONSET_HOP)
    tg_mean = tg.mean(axis=1)
    bpm = librosa.tempo_frequencies(tg.shape[0], hop_length=ONSET_HOP, sr=sr)
    order = np.argsort(bpm)
    sal = np.interp(_BPM_GRID, bpm[order], tg_mean[order])
    sal = sal / (sal.max() + 1e-8)

    tgr = librosa.feature.tempogram_ratio(
        onset_envelope=onset, sr=sr, hop_length=ONSET_HOP).mean(axis=1)

    # Onset autocorrelation, sampled at k beats. Normalized so lag 0 == 1.
    ac = librosa.autocorrelate(onset)
    ac = ac / (ac[0] + 1e-8)
    frames_per_beat = (60.0 / tempo) * sr / ONSET_HOP
    lags = np.round(_BEAT_MULTIPLES * frames_per_beat).astype(int)
    meter_ac = np.array([ac[l] if 0 < l < len(ac) else 0.0 for l in lags], dtype=np.float32)
    pulse_clarity = float(ac[1:].max()) if len(ac) > 1 else 0.0

    stats = np.array([
        np.log1p(tempo), pulse_clarity,
        onset.mean(), onset.std(),
        np.percentile(onset, 90), np.percentile(onset, 10),
    ], dtype=np.float32)
    am = _accent_meter(onset, sr)
    return np.concatenate([stats, sal.astype(np.float32), tgr.astype(np.float32), meter_ac, am])


def _accent_meter(onset: np.ndarray, sr: int) -> np.ndarray:
    """Beat-synchronous accent + meter cues (17 dims), phase-invariant.

    Meter periodicity: autocorrelation of the beat-strength sequence at 2/3/4/5/6 beats
    (a librosa-native time-signature cue). Accent profile: beat strengths folded into
    2/3/4-beat bars, sorted descending (rotation-invariant, so no downbeat needed) -> how
    peaked the accent is; plus its spread. Distinguishes meter families and accent
    strength, though not WHICH beat is stressed (that needs a downbeat tracker).
    """
    import librosa
    try:
        _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=ONSET_HOP)
    except Exception:
        beats = np.array([], dtype=int)
    if len(beats) < 8:
        return np.zeros(5 + (2 + 3 + 4) + 3, dtype=np.float32)

    bs = onset[beats].astype(np.float64)
    bs = bs / (bs.mean() + 1e-8)
    d = bs - bs.mean()
    ac = np.correlate(d, d, mode="full")[len(d) - 1:]
    ac = ac / (ac[0] + 1e-8)
    meter_scores = np.array([ac[m] if m < len(ac) else 0.0 for m in (2, 3, 4, 5, 6)])

    profs, contrasts = [], []
    for m in (2, 3, 4):
        prof, cnt = np.zeros(m), np.zeros(m)
        for i, s in enumerate(bs):
            prof[i % m] += s
            cnt[i % m] += 1
        prof = prof / np.maximum(cnt, 1)
        prof = prof / (prof.sum() + 1e-8)
        profs.append(np.sort(prof)[::-1])  # descending -> rotation-invariant
        contrasts.append(prof.std())
    return np.concatenate([meter_scores, np.concatenate(profs), contrasts]).astype(np.float32)


def _stem(path: str) -> str:
    return hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:16]


def _cached(cache_dir: str, sub: str, path: str, version, clip_s, hop_s):
    """Return (array_or_None, save_path) for a cached block."""
    d = os.path.join(cache_dir, sub)
    os.makedirs(d, exist_ok=True)
    fp = os.path.join(d, f"{_stem(path)}_v{version}_{clip_s}_{hop_s}.npz")
    if os.path.exists(fp):
        return np.load(fp)["a"], fp
    return None, fp


def _subsample(arr: np.ndarray, max_clips: int | None) -> np.ndarray:
    """Evenly-spaced subset of clips — used at inference to skip most clips for speed."""
    if max_clips and len(arr) > max_clips:
        return arr[np.linspace(0, len(arr) - 1, max_clips).astype(int)]
    return arr


def track_features(path: str, cache_dir: str | None = None, clip_s: float = 20.0,
                   hop_s: float = 10.0, use_rhythm: bool = True, device: str | None = None,
                   backbone: str = "panns", max_clips: int | None = None) -> np.ndarray:
    """Return per-clip features for one track -> (n_clips, dim). Blocks cached separately.

    backbone: "panns" (AudioSet CNN14, 32 kHz, 2048-d) or "mert" (music-pretrained, 24 kHz,
    768-d). The rhythm block (v4) is shared/reused across backbones since it's SR-agnostic.
    max_clips: inference-only speedup — process only this many evenly-spaced clips (assumes no
    cache_dir, so emb + rhythm are both recomputed on the same subset and stay aligned).
    """
    if backbone == "both":  # PANNs (timbre) + MERT (feel), both from cache
        emb = np.concatenate([_emb_block(path, cache_dir, clip_s, hop_s, "panns", device, max_clips),
                              _emb_block(path, cache_dir, clip_s, hop_s, "mert", device, max_clips)], axis=1)
    else:
        emb = _emb_block(path, cache_dir, clip_s, hop_s, backbone, device, max_clips)

    rhy = rhy_fp = None
    if use_rhythm:
        if cache_dir:
            rhy, rhy_fp = _cached(cache_dir, "rhythm", path, RHYTHM_VERSION, clip_s, hop_s)
        if rhy is None:  # rhythm always at SR (32 kHz); usually a cache hit
            clips32 = _subsample(chop_clips(load_audio(path, sr=SR), SR, clip_s, hop_s), max_clips)
            rhy = np.stack([_rhythm(c) for c in clips32])
            if rhy_fp:
                np.savez_compressed(rhy_fp, a=rhy)

    return np.concatenate([emb, rhy], axis=1).astype(np.float32) if use_rhythm else emb


def _emb_block(path, cache_dir, clip_s, hop_s, backbone, device, max_clips=None):
    """One backbone's per-clip embedding (cached), recomputed on miss."""
    sub, ver, bb_sr = ("mert", MERT_VERSION, MERT_SR) if backbone == "mert" else ("emb", EMB_VERSION, SR)
    emb, fp = _cached(cache_dir, sub, path, ver, clip_s, hop_s) if cache_dir else (None, None)
    if emb is None:
        clips = _subsample(chop_clips(load_audio(path, sr=bb_sr), bb_sr, clip_s, hop_s), max_clips)
        emb = _mert_embed(clips, device) if backbone == "mert" else _embed(clips, device)
        if fp:
            np.savez_compressed(fp, a=emb)
    return emb


if __name__ == "__main__":
    try:
        tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(SR * 8) / SR).astype(np.float32)
        r = _rhythm(tone)
        assert r.ndim == 1 and np.isfinite(r).all()
        print(f"features.py: rhythm block OK, dim={r.shape[0]}")
    except ImportError as e:
        print(f"features.py: skipped self-check (missing dep: {e.name}). Install requirements.txt.")
