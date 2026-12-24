import asyncio, json, subprocess, wave, os, sys
import edge_tts

BUILD = r"D:\WpfControls\SasDataDiff\promo\build"
VOICE = "zh-CN-XiaoxiaoNeural"
RATE = "+8%"

LINES = [
    ("s1", "在萨斯项目里，核对两个版本的数据集，还在靠肉眼一行行比对吗？"),
    ("s2", "认识萨斯 Data Diff。一款基于 Rust 打造的桌面端萨斯数据集对比工具。"),
    ("s3a", "左右各选一个文件夹，再各选一个萨斯数据文件，对比自动开始。"),
    ("s3b", "变量名不区分大小写，列顺序不同也不受影响；逐行逐列高亮，值变更、仅左、仅右，一目了然。"),
    ("s4", "单击任意单元格，下方并排展示左右完整值，字符级差异高亮；不可见字符以十六进制呈现，微小的数值差异也不会漏掉。"),
    ("s5", "自动识别 UTF-8、GBK 等多种编码；文件更新后自动刷新；明暗主题随心切换。"),
    ("s6", "萨斯 Data Diff，让每一次数据核对，都准确、快速、安心。"),
]
FFMPEG = __import__("imageio_ffmpeg").get_ffmpeg_exe()

async def synth():
    os.makedirs(os.path.join(BUILD, "voice"), exist_ok=True)
    for key, text in LINES:
        mp3 = os.path.join(BUILD, "voice", key + ".mp3")
        if not os.path.exists(mp3) or os.path.getsize(mp3) < 1000:
            c = edge_tts.Communicate(text, VOICE, rate=RATE)
            await c.save(mp3)
        wav = os.path.join(BUILD, "voice", key + ".wav")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", mp3, "-ar", "48000", "-ac", "1", wav], check=True)
    out = []
    for key, text in LINES:
        wav = os.path.join(BUILD, "voice", key + ".wav")
        with wave.open(wav) as w:
            dur = w.getnframes() / w.getframerate()
        out.append({"key": key, "text": text, "dur": round(dur, 3)})
        print(key, round(dur, 3), text)
    with open(os.path.join(BUILD, "narration.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

asyncio.run(synth())
