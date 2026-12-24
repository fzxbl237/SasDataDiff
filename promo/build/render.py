import os, time, json, subprocess, glob, sys
from playwright.sync_api import sync_playwright
import imageio_ffmpeg

BUILD = r"D:\WpfControls\SasDataDiff\promo\build"
OUT = r"D:\WpfControls\SasDataDiff\promo\SasDataDiff-宣传视频.mp4"
url = "file:///" + os.path.join(BUILD, "promo.html").replace("\\", "/")
with open(os.path.join(BUILD, "timeline.json"), encoding="utf-8") as f:
    TL = json.load(f)
FPS = 30
TOTAL = int(round(TL["duration"] * FPS))
FRAMES = os.path.join(BUILD, "frames")
os.makedirs(FRAMES, exist_ok=True)
for f in glob.glob(os.path.join(FRAMES, "test_*.jpg")):
    os.remove(f)

t0 = time.time()
with sync_playwright() as p:
    b = p.chromium.launch(headless=True, channel="chrome", args=["--disable-gpu", "--force-color-profile=srgb"])
    pg = b.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    pg.goto(url)
    pg.wait_for_function("window.__ready === true")
    done = 0
    for i in range(TOTAL):
        path = os.path.join(FRAMES, f"f_{i:05d}.jpg")
        if os.path.exists(path) and os.path.getsize(path) > 15000:
            done += 1
            continue
        t = i / FPS
        pg.evaluate("(t) => window.renderAt(t)", t)
        pg.screenshot(path=path, type="jpeg", quality=94, animations="disabled")
        done += 1
        if i % 150 == 0:
            el = time.time() - t0
            print(f"frame {i}/{TOTAL} elapsed {el:.0f}s", flush=True)
    b.close()
print(f"frames done: {done} in {time.time()-t0:.0f}s", flush=True)

ff = imageio_ffmpeg.get_ffmpeg_exe()
inp = os.path.join(FRAMES, "f_%05d.jpg")
cmd = [ff, "-y", "-hide_banner", "-loglevel", "warning", "-framerate", str(FPS), "-start_number", "0", "-i", inp,
       "-i", os.path.join(BUILD, "mix.wav"),
       "-vf", "scale=1920:1080:flags=lanczos:in_range=full:out_range=limited,format=yuv420p",
       "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-profile:v", "high", "-level", "4.2",
       "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
       "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
       "-movflags", "+faststart", "-shortest", OUT]
print("encoding...", flush=True)
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
print("ffmpeg rc", r.returncode)
if r.stderr.strip():
    print(r.stderr[-3000:])
print("output:", OUT, os.path.getsize(OUT) if os.path.exists(OUT) else "MISSING")
