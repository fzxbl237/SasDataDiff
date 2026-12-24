import json, os, wave, math
import numpy as np

BUILD = r"D:\WpfControls\SasDataDiff\promo\build"
SR = 48000
with open(os.path.join(BUILD, "timeline.json"), encoding="utf-8") as f:
    TL = json.load(f)
T = TL["duration"]
N = int(round(T * SR))
t = np.arange(N, dtype=np.float64) / SR
rng = np.random.default_rng(20261223)

def add(buf, start, arr, gain=1.0):
    i0 = int(round(start * SR))
    if i0 >= N: return
    if i0 < 0:
        arr = arr[-i0:]; i0 = 0
    n = min(len(arr), N - i0)
    if n <= 0: return
    buf[i0:i0+n] += arr[:n] * gain

def read_wav_mono(path):
    with wave.open(path) as w:
        assert w.getframerate() == SR, w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
        if w.getnchannels() > 1:
            data = data.reshape(-1, w.getnchannels()).mean(axis=1)
    return data

# ---------------- voice ----------------
voiceL = np.zeros(N); voiceR = np.zeros(N)
for line in TL["lines"]:
    clip = read_wav_mono(os.path.join(BUILD, "voice", line["key"] + ".wav"))
    clip = clip - clip.mean()
    peak = np.max(np.abs(clip)) + 1e-9
    clip *= 0.86 / peak
    # gentle edge fades
    fl = int(0.008 * SR); clip[:fl] *= np.linspace(0, 1, fl); clip[-fl:] *= np.linspace(1, 0, fl)
    add(voiceL, line["start"], clip); add(voiceR, line["start"], clip)

# ---------------- music ----------------
musicL = np.zeros(N); musicR = np.zeros(N)

BAR = 2.4  # 100 BPM, 4 beats
CHORDS = [
    {"root": 73.42,  "notes": [146.83, 174.61, 220.00, 329.63]},  # Dm9
    {"root": 73.42,  "notes": [146.83, 174.61, 220.00, 329.63]},
    {"root": 58.27,  "notes": [116.54, 146.83, 174.61, 220.00]},  # Bbmaj7
    {"root": 58.27,  "notes": [116.54, 146.83, 174.61, 220.00]},
    {"root": 87.31,  "notes": [130.81, 164.81, 220.00, 261.63]},  # Fmaj7
    {"root": 87.31,  "notes": [130.81, 164.81, 220.00, 261.63]},
    {"root": 65.41,  "notes": [130.81, 164.81, 196.00, 293.66]},  # Cadd9
    {"root": 65.41,  "notes": [130.81, 164.81, 196.00, 293.66]},
]
nbar = int(math.ceil(T / BAR)) + 1
for bi in range(nbar):
    ch = CHORDS[bi % len(CHORDS)]
    st = bi * BAR - 0.12
    dur = BAR + 0.55
    n = int(dur * SR)
    tt = np.arange(n) / SR
    env = np.clip(tt / 0.45, 0, 1) * np.clip((dur - tt) / 0.7, 0, 1)
    env = env * (0.86 + 0.14 * np.sin(2 * np.pi * 0.11 * (tt + st)))
    for ni, f in enumerate(ch["notes"]):
        for side, det in ((0, -0.0016), (1, 0.0016)):
            ff = f * (1 + det)
            w = np.sin(2 * np.pi * ff * tt) + 0.34 * np.sin(2 * np.pi * 2 * ff * tt) + 0.16 * np.sin(2 * np.pi * 3 * ff * tt) + 0.07 * np.sin(2 * np.pi * 4 * ff * tt)
            # slow tremolo per note
            w *= 0.85 + 0.15 * np.sin(2 * np.pi * (0.14 + 0.03 * ni) * tt + ni * 1.3)
            arr = w * env * 0.045
            add(musicL if side == 0 else musicR, st, arr)
    # bass
    f = ch["root"]
    b = (np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(2 * np.pi * 2 * f * tt)) * env
    b *= 0.72 + 0.28 * np.sin(2 * np.pi * tt / 0.6) ** 2
    add(musicL, st, b * 0.085); add(musicR, st, b * 0.085)

# arp (8th notes)
patterns = [[0, 2, 1, 3, 2, 1, 3, 2], [0, 1, 2, 3, 2, 3, 1, 2], [0, 2, 3, 1, 2, 0, 3, 1], [0, 1, 3, 2, 1, 3, 2, 1]]
step = 0.3
nsteps = int((T - 2.5) / step)
for si in range(nsteps):
    st0 = 2.2 + si * step
    bi = int(st0 / BAR)
    ch = CHORDS[bi % len(CHORDS)]
    pat = patterns[(bi // 4) % len(patterns)]  # change pattern every 4 bars
    idx = pat[si % 8]
    f = ch["notes"][idx] * 2.0 if idx < 2 else ch["notes"][idx]
    for echo in range(3):
        st = st0 + echo * step
        if st >= T - 0.2: continue
        n = int(0.75 * SR)
        tt = np.arange(n) / SR
        envp = np.minimum(1, tt / 0.004) * np.exp(-tt * (5.2 + echo * 1.4))
        w = (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(2 * np.pi * 2 * f * tt) + 0.12 * np.sin(2 * np.pi * 3 * f * tt)) * envp
        g = 0.036 * (0.48 ** echo)
        pan = (0.30 if (si + echo) % 2 == 0 else 0.75)
        add(musicL, st, w * g * (1 - pan)); add(musicR, st, w * g * pan)

# soft kick + shaker from ~8s to ~52s
for beat_i in range(int(T / 0.6)):
    bt = beat_i * 0.6
    if 8.0 <= bt <= 52.0:
        if beat_i % 2 == 0:
            n = int(0.3 * SR)
            tt = np.arange(n) / SR
            phase = 45 * tt + (80.0 / 15.0) * (1 - np.exp(-15 * tt))
            k = np.sin(2 * np.pi * phase) * np.exp(-tt * 11.5) * np.minimum(1, tt / 0.003)
            add(musicL, bt, k * 0.11); add(musicR, bt, k * 0.11)
        # shaker on 8th off-beat
        st = bt + 0.3
        n = int(0.08 * SR)
        tt = np.arange(n) / SR
        noise = rng.standard_normal(n)
        noise = np.concatenate([[0], np.diff(noise)])  # highpass-ish
        sh = noise * np.exp(-tt * 55) * np.minimum(1, tt / 0.002)
        pan = 0.35 if beat_i % 2 == 0 else 0.65
        add(musicL, st, sh * 0.014 * (1 - pan)); add(musicR, st, sh * 0.014 * pan)

# overall music envelope (fade in / out + section dynamics)
menv = np.clip(t / 1.8, 0, 1) * np.clip((T - t) / 2.4, 0, 1)
# slightly lift in main body
menv *= 0.86 + 0.14 * np.clip((t - 15.0) / 4.0, 0, 1) * np.clip((56.0 - t) / 4.0, 0, 1)
musicL *= menv; musicR *= menv
bed = np.stack([musicL, musicR])
# normalize bed RMS to target
act = slice(int(6 * SR), int(56 * SR))
rms = np.sqrt(np.mean(bed[:, act] ** 2))
target_rms = 0.048
bed *= target_rms / (rms + 1e-12)

# ---------------- sfx ----------------
sfxL = np.zeros(N); sfxR = np.zeros(N)
for ev in TL["events"]:
    et = ev["time"]; typ = ev["type"]
    if typ == "whoosh":
        dur = 0.95; n = int(dur * SR); tt = np.arange(n) / SR
        x = tt / dur
        envw = np.sin(np.pi * np.clip(x * 1.15, 0, 1)) ** 2.2
        noise = rng.standard_normal(n)
        soft = np.convolve(noise, np.ones(10) / 10, mode="same")
        sweep = np.sin(2 * np.pi * (280 + 1300 * x ** 2) * tt) * 0.22
        sig = (soft * 0.8 + sweep * 0.25) * envw * 0.085
        add(sfxL, et - 0.42, sig * 0.85); add(sfxR, et - 0.42, sig)
    elif typ == "click":
        n = int(0.09 * SR); tt = np.arange(n) / SR
        sig = (np.sin(2 * np.pi * 1550 * tt) * np.exp(-tt * 75) + 0.5 * np.sin(2 * np.pi * 920 * tt) * np.exp(-tt * 95) + rng.standard_normal(n) * np.exp(-tt * 260) * 0.25) * 0.105
        add(sfxL, et, sig * 0.9); add(sfxR, et, sig)
    elif typ == "pop":
        n = int(0.28 * SR); tt = np.arange(n) / SR
        sig = (np.sin(2 * np.pi * (780 + 320 * tt / 0.28) * tt) * np.exp(-tt * 15) + 0.4 * np.sin(2 * np.pi * 1560 * tt) * np.exp(-tt * 22)) * 0.075
        add(sfxL, et, sig * 0.85); add(sfxR, et, sig)
    elif typ == "soft":
        n = int(0.45 * SR); tt = np.arange(n) / SR
        sig = (np.sin(2 * np.pi * 170 * tt) * np.exp(-tt * 11) + 0.4 * np.sin(2 * np.pi * 520 * tt) * np.exp(-tt * 18)) * 0.075
        add(sfxL, et, sig * 0.9); add(sfxR, et, sig)

# ---------------- ducking ----------------
vmono = 0.5 * (voiceL + voiceR)
# box smoothing of |voice|
win = int(0.24 * SR)
a = np.abs(vmono)
c = np.cumsum(a, dtype=np.float64)
env = np.empty_like(c)
env[:win] = c[:win] / np.arange(1, win + 1)
env[win:] = (c[win:] - c[:-win]) / win
# second smoothing
c2 = np.cumsum(env, dtype=np.float64); win2 = int(0.16 * SR)
env2 = np.empty_like(c2)
env2[:win2] = c2[:win2] / np.arange(1, win2 + 1)
env2[win2:] = (c2[win2:] - c2[:-win2]) / win2
active = np.clip(env2 / 0.045, 0, 1)
duck = 1.0 - 0.45 * active
bed[0] *= duck; bed[1] *= duck

# ---------------- mix ----------------
mixL = voiceL + bed[0] + sfxL
mixR = voiceR + bed[1] + sfxR
mix = np.stack([mixL, mixR])
peak = np.max(np.abs(mix))
print("pre-peak", round(float(peak), 4), "voice rms", round(float(np.sqrt(np.mean(vmono**2))), 4), "bed rms", round(float(np.sqrt(np.mean(bed[0]**2))), 4))
# soft limiter
mix = np.tanh(mix * 1.05) / 1.05
peak2 = np.max(np.abs(mix))
print("post-peak", round(float(peak2), 4))
# final safety normalize if too hot
if peak2 > 0.96:
    mix *= 0.96 / peak2
print("final peak", round(float(np.max(np.abs(mix))), 4))

out = os.path.join(BUILD, "mix.wav")
pcm = np.clip(mix.T * 32767.0, -32768, 32767).astype(np.int16)
with wave.open(out, "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("wrote", out, "duration", round(len(pcm) / SR, 3))
