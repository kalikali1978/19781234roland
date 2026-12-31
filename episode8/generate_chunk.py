"""Episode 8: generate ONE short chunk (33-71 words; most 33-51, chunks 25/26 are 70/71) in a single Chatterbox call
(cloned voice, short chunks per standing order; never one long generation).
Stock generate() caps speech at max_new_tokens=1000 (~40s); we wrap t3.inference
to raise the cap so the whole chunk generates in one call without truncation.
Settings identical to approved local clone (Ep5/Ep6 route)."""
import argparse, json, os, time
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import torch
torch.set_num_threads(os.cpu_count() or 4)
from chatterbox.tts import ChatterboxTTS
import soundfile as sf

ap = argparse.ArgumentParser(); ap.add_argument("--chunk", required=True)
ap.add_argument("--base", default=os.path.dirname(os.path.abspath(__file__)),
                help="episode8/ folder holding chunks.json + decrypted voice ref")
a = ap.parse_args()
chunks = {c["chunk"]: c for c in json.load(open(os.path.join(a.base, "chunks.json")))}
c = chunks[a.chunk]; text = c["text"]
print(f"chunk {a.chunk}: {c['words']} words, one generation", flush=True)
t0 = time.time()
model = ChatterboxTTS.from_pretrained(device="cpu")
print(f"model loaded {time.time()-t0:.0f}s", flush=True)
_orig = model.t3.inference
def _inference(*args, **kw):
    kw["max_new_tokens"] = 3000  # whole ~60s chunk in one call (stock cap 1000 truncates)
    return _orig(*args, **kw)
model.t3.inference = _inference
t1 = time.time()
wav = model.generate(text, audio_prompt_path=os.path.join(a.base, "my_voice_ref_30s.wav"),
                     exaggeration=0.45, cfg_weight=0.5, temperature=0.7)
os.makedirs(os.path.join(a.base, "out"), exist_ok=True)
out = os.path.join(a.base, "out", f"chunk_{a.chunk}.wav")
sf.write(out, wav.squeeze(0).numpy(), model.sr)
dur = wav.shape[-1] / model.sr
print(f"SAVED {out} duration={dur:.1f}s gen_seconds={time.time()-t1:.0f} total={time.time()-t0:.0f}", flush=True)
json.dump({"chunk": a.chunk, "words": c["words"], "duration": dur,
           "gen_seconds": time.time()-t1}, open(os.path.join(a.base, "out", f"chunk_{a.chunk}.json"), "w"))
