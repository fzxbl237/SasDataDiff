import json, os
BUILD = r"D:\WpfControls\SasDataDiff\promo\build"
with open(os.path.join(BUILD, "narration.json"), encoding="utf-8") as f:
    narr = {d["key"]: d for d in json.load(f)}

scenes = [
    {"id": "s1", "start": 0.0, "end": 7.2},
    {"id": "s2", "start": 7.2, "end": 15.7},
    {"id": "s3", "start": 15.7, "end": 32.55},
    {"id": "s4", "start": 32.55, "end": 45.05},
    {"id": "s5", "start": 45.05, "end": 54.25},
    {"id": "s6", "start": 54.25, "end": 61.6},
]
line_starts = {
    "s1": 0.45,
    "s2": 7.65,
    "s3a": 16.10,
    "s3b": 22.55,
    "s4": 32.90,
    "s5": 45.45,
    "s6": 54.65,
}
lines = []
for key, st in line_starts.items():
    d = narr[key]["dur"]
    lines.append({"key": key, "start": st, "end": round(st + d, 3), "dur": d, "text": narr[key]["text"]})

# scene-local event times for sfx / sync
events = [
    {"name": "left_click", "type": "click", "time": 15.7 + 0.95},
    {"name": "left_selected", "type": "pop", "time": 15.7 + 1.22},
    {"name": "right_click", "type": "click", "time": 15.7 + 2.05},
    {"name": "right_selected", "type": "pop", "time": 15.7 +2.32},
    {"name": "table_done", "type": "soft", "time": 15.7 + 4.15},
    {"name": "callout_a", "type": "pop", "time": 15.7 + 7.35},
    {"name": "callout_b", "type": "pop", "time": 15.7 + 10.75},
    {"name": "s3_cell_click", "type": "click", "time": 15.7 + 15.85},
    {"name": "s4_cell_click", "type": "click", "time": 32.55 + 0.75},
    {"name": "s4_hex_pop", "type": "pop", "time": 32.55 + 6.2},
    {"name": "s4_num_pop", "type": "soft", "time": 32.55 + 8.5},
    {"name": "s5_refresh", "type": "soft", "time": 45.05 + 3.4},
    {"name": "s5_theme", "type": "click", "time": 45.05 + 5.8},
]
for sc in scenes[1:]:
    events.append({"name": "whoosh_" + sc["id"], "type": "whoosh", "time": round(sc["start"] - 0.05, 2)})

tl = {"duration": scenes[-1]["end"], "fps": 30, "scenes": scenes, "lines": lines, "events": events,
      "narr": {k: narr[k]["dur"] for k in narr}}
for fn, js in ((os.path.join(BUILD, "timeline.json"), None), (os.path.join(BUILD, "timeline.js"), "window.TIMELINE = ")):
    with open(fn, "w", encoding="utf-8") as f:
        data = json.dumps(tl, ensure_ascii=False, indent=2)
        if js:
            f.write(js + data + ";\n")
        else:
            f.write(data)
print(json.dumps({"duration": tl["duration"], "lines": lines}, ensure_ascii=False, indent=1))
