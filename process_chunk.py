"""Ep2 remake: one generated chunk -> two-pass loudnorm -16 LUFS voice.wav,
faster-whisper (tiny.en) word timings words.json, ASR verify vs script text.
Same method as Ep3 prepare.py, run inside each parallel matrix job.
Fails the job if ASR ratio < 0.80 (Ep3 chunks scored 0.894-0.993)."""
import argparse, difflib, json, os, re, subprocess, sys, wave
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--chunk", required=True); a = ap.parse_args()
cid = a.chunk
chunks = {c["chunk"]: c for c in json.load(open("chunks.json"))}
text = chunks[cid]["text"]
src = f"out/chunk_{cid}.wav"
assert os.path.exists(src), src

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAIL", cmd, "\n", r.stderr[-2000:]); sys.exit(1)
    return r

# two-pass loudnorm I=-16 TP=-1.5 LRA=11 (Ep3 prepare.py exact)
r = subprocess.run(["ffmpeg", "-i", src, "-af",
                    "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
                    "-f", "null", "-"], capture_output=True, text=True)
meas = json.loads(re.search(r'\{\s*"input_i".*?\}', r.stderr, re.S).group(0))
af = (f"loudnorm=I=-16:TP=-1.5:LRA=11:measured_I={meas['input_i']}:measured_TP={meas['input_tp']}"
      f":measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}"
      f":offset={meas['target_offset']}:linear=true")
voice = f"out/voice_{cid}.wav"
run(["ffmpeg", "-y", "-v", "error", "-i", src, "-af", af,
     "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", voice])
dur = float(subprocess.check_output(
    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
     "-of", "csv=p=0", voice]).decode().strip())
print(cid, "loudnorm -16 done dur", round(dur, 2), "input_i", meas["input_i"], flush=True)

# whisper word timings: 24kHz voice -> 16kHz first or timestamps inflate 1.5x (Ep3 fix)
wav16 = f"out/voice16_{cid}.wav"
run(["ffmpeg", "-y", "-v", "error", "-i", voice, "-ar", "16000", "-ac", "1",
     "-c:a", "pcm_s16le", wav16])
w = wave.open(wav16)
audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
w.close(); os.remove(wav16)
from faster_whisper import WhisperModel
model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
segs, info = model.transcribe(audio, word_timestamps=True, vad_filter=True)
words, lines = [], []
for s in segs:
    lines.append(s.text.strip())
    for wd in (s.words or []):
        words.append({"w": wd.word.strip(), "s": round(wd.start, 3), "e": round(wd.end, 3)})
json.dump(words, open(f"out/words_{cid}.json", "w"), indent=1)

def norm(s): return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
asr = " ".join(lines)
ratio = difflib.SequenceMatcher(None, norm(text), norm(asr)).ratio()
report = {"chunk": cid, "ratio": round(ratio, 3), "duration": round(dur, 3),
          "script_words": len(norm(text)), "asr_words": len(norm(asr)),
          "timed_words": len(words), "loudnorm_input_i": meas["input_i"], "asr": asr}
json.dump(report, open(f"out/asr_{cid}.json", "w"), indent=1)
print(cid, "ASR ratio", round(ratio, 3), "timed_words", len(words),
      "/", len(norm(text)), flush=True)
if ratio < 0.80:
    print(f"ASR GATE FAIL chunk {cid}: ratio {ratio:.3f} < 0.80 - re-dispatch this chunk only")
    sys.exit(1)
print(cid, "PROCESS OK")
