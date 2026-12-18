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

# ASR writes digits ("1,000", "2027", "1st"); the script spells numbers out
# ("one thousand", "twenty twenty seven", "first"). Expand digit tokens to
# words on BOTH sides so they compare equal. ASR gate stays 0.80.
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
        "nine": "ninth", "twelve": "twelfth", "twenty": "twentieth", "thirty": "thirtieth",
        "forty": "fortieth", "fifty": "fiftieth", "sixty": "sixtieth", "seventy": "seventieth",
        "eighty": "eightieth", "ninety": "ninetieth", "hundred": "hundredth",
        "thousand": "thousandth", "million": "millionth", "billion": "billionth"}
def _card(n):
    if n < 20: return _ONES[n]
    if n < 100: return _TENS[n // 10 - 2] + (" " + _ONES[n % 10] if n % 10 else "")
    if n < 1000: return _ONES[n // 100] + " hundred" + (" " + _card(n % 100) if n % 100 else "")
    for v, w in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (10**3, "thousand")):
        if n >= v: return _card(n // v) + " " + w + (" " + _card(n % v) if n % v else "")
def _num_words(tok):
    if "." in tok:
        a, b = tok.split(".", 1)
        return _card(int(a or 0)) + " point " + " ".join(_ONES[int(d)] for d in b)
    n = int(tok)
    if 1900 <= n <= 2099:  # year style: 2027 -> twenty twenty seven
        hi, lo = divmod(n, 100)
        if lo == 0: return "two thousand" if n == 2000 else _card(hi) + " hundred"
        return _card(hi) + " " + ("oh " + _ONES[lo] if lo < 10 else _card(lo))
    return _card(n)
def _ord_words(tok):
    parts = _card(int(tok)).split()
    parts[-1] = _ORD.get(parts[-1], parts[-1] + "th")
    return " ".join(parts)
def norm(s):
    s = re.sub(r"(?<=\d),(?=\d)", "", s.lower().replace("%", " percent "))  # 1,000 -> 1000
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: _ord_words(m.group(1)), s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", lambda m: _num_words(m.group(0)), s)
    return re.sub(r"[^a-z ]", " ", s).split()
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
