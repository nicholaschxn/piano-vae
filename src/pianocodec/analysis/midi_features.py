"""Align codec tokens with MIDI ground truth.

MAESTRO pairs every recording with a MIDI file captured from the
performance, so for each latent frame we know which keys are held, how hard
the last note was struck, whether the sustain pedal is down, and so on. These
functions build a frame-level table of (tokens for every RVQ stage, MIDI
features, local RMS) that the analysis code works from.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import Config
from ..data import load_audio, split_into_clips

SUSTAIN_PEDAL_CC = 64


def match_audio_midi(audio_dir, midi_dir) -> list[dict]:
    """Pair `<name>.wav` in `audio_dir` with `<name>.midi` in `midi_dir`."""
    pairs = []
    for wav in sorted(Path(audio_dir).glob("*.wav")):
        midi = Path(midi_dir) / f"{wav.stem}.midi"
        if midi.exists():
            pairs.append({"wav": str(wav), "midi": str(midi), "name": wav.stem})
    return pairs


def note_arrays(midi) -> dict:
    """Flatten all notes in a pretty_midi.PrettyMIDI into parallel arrays."""
    notes = [n for inst in midi.instruments for n in inst.notes]
    return {
        "starts": np.array([n.start for n in notes]),
        "ends": np.array([n.end for n in notes]),
        "pitches": np.array([n.pitch for n in notes]),
        "velocities": np.array([n.velocity for n in notes]),
    }


def pedal_arrays(midi) -> tuple[np.ndarray, np.ndarray]:
    """Sustain-pedal events as time-sorted (times, values)."""
    events = sorted((cc.time, cc.value) for inst in midi.instruments
                    for cc in inst.control_changes if cc.number == SUSTAIN_PEDAL_CC)
    if not events:
        return np.array([0.0]), np.array([0])
    times, values = zip(*events)
    return np.array(times), np.array(values)


def frame_features(notes: dict, pedal_times: np.ndarray, pedal_values: np.ndarray, t: float) -> dict:
    """MIDI state at time `t` (seconds)."""
    starts, ends = notes["starts"], notes["ends"]

    active = (starts <= t) & (t < ends)
    active_pitches = notes["pitches"][active].tolist()

    before = pedal_times <= t
    pedal_held = bool(before.any() and pedal_values[before][-1] >= 64)

    onset = starts <= t
    if onset.any():
        last = np.argmax(np.where(onset, starts, -np.inf))
        velocity = int(notes["velocities"][last])
        time_since_onset = float(t - starts[last])
    else:
        velocity, time_since_onset = 0, -1.0

    # Keys already released but still ringing because the pedal went down before they ended.
    pedal_pitches = []
    if pedal_held:
        downs = pedal_times[(pedal_values >= 64) & before]
        last_down = downs[-1] if len(downs) else 0.0
        ringing = (ends <= t) & (ends >= last_down) & ~active
        pedal_pitches = notes["pitches"][ringing].tolist()

    return {
        "active_pitches": active_pitches,
        "notes_active": len(active_pitches),
        "notes_pedal": len(pedal_pitches),
        "polyphony": len(active_pitches) + len(pedal_pitches),
        "velocity": velocity,
        "pedal_held": int(pedal_held),
        "time_since_last_note": time_since_onset,
        "mean_active_pitch": float(np.mean(active_pitches)) if active_pitches else np.nan,
        "mean_pedal_pitch": float(np.mean(pedal_pitches)) if pedal_pitches else np.nan,
    }


@torch.no_grad()
def build_token_table(model, pairs: list[dict], device, step_seconds: float = 0.1,
                      rms_window_seconds: float = 0.05, batch_size: int = 32) -> pd.DataFrame:
    """One row per sampled latent frame: tokens for every RVQ stage, MIDI features, and local RMS."""
    import pretty_midi

    config: Config = model.config
    model.eval()
    step = max(1, round(step_seconds * config.frame_rate))
    half_window = int(rms_window_seconds / 2 * config.sample_rate)
    rows = []

    for pair in pairs:
        midi = pretty_midi.PrettyMIDI(pair["midi"])
        notes = note_arrays(midi)
        pedal_t, pedal_v = pedal_arrays(midi)

        waveform = load_audio(pair["wav"], config.sample_rate)
        clips = split_into_clips(waveform, config.clip_samples)
        codes = torch.cat([model.encode(clips[i:i + batch_size].to(device)).cpu()
                           for i in range(0, len(clips), batch_size)]).numpy()   # (N, frames, Q)
        audio = clips.squeeze(1).numpy()

        for clip_i in range(len(clips)):
            for frame in range(0, config.frames_per_clip, step):
                t = clip_i * config.clip_seconds + frame / config.frame_rate
                center = frame * config.hop_length
                window = audio[clip_i, max(0, center - half_window):center + half_window]

                row = frame_features(notes, pedal_t, pedal_v, t)
                row["rms"] = float(np.sqrt(np.mean(window ** 2)))
                row["file"] = pair["name"]
                row["time"] = t
                for q in range(codes.shape[-1]):
                    row[f"token_cb{q}"] = int(codes[clip_i, frame, q])
                rows.append(row)

    return pd.DataFrame(rows)
