"""Milo cloned-voice FIX (ending only) on GitHub runner.

Why: first run's c_main chunk was 733 chars / 126 words and Chatterbox
truncated it -- "A collector raised one finger. Sold." never made it.
Fix: regenerate ONLY the ending as short chunks (<=66 chars), splice
locally into the existing cloned take at 56.38s (silence before
"The auctioneer went silent"), keeping the original "Four million."
tail and the 0.9s beat. f_final is generated as a backup tail only.

Chatterbox locked settings: exaggeration 0.45, cfg 0.5, temp 0.7.
Voice ref decrypted from voice.enc by workflow (secret EP4_AES_KEY),
never committed plain. Artifact uploaded encrypted.
"""
import os, time
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import torch
torch.set_num_threads(os.cpu_count() or 4)
from chatterbox.tts import ChatterboxTTS
import soundfile as sf

SEGMENTS = [
    ("e_ending", 0.45,
     "The auctioneer went silent. A collector raised one finger. \"Sold.\""),
    ("f_final", 0.45, "Four million."),
]
assert all(len(t) <= 200 for _, _, t in SEGMENTS), "chunk too long"

model = ChatterboxTTS.from_pretrained(device="cpu")
_orig = model.t3.inference
def _inference(*args, **kw):
    kw["max_new_tokens"] = 1000
    return _orig(*args, **kw)
model.t3.inference = _inference
os.makedirs("out", exist_ok=True)
for name, exag, text in SEGMENTS:
    t1 = time.time()
    wav = model.generate(text, audio_prompt_path="my_voice_ref_30s.wav",
                         exaggeration=exag, cfg_weight=0.5, temperature=0.7)
    dur = wav.shape[-1] / model.sr
    sf.write(f"out/{name}.wav", wav.squeeze(0).numpy(), model.sr)
    print(f"SAVED {name} chars={len(text)} words={len(text.split())} "
          f"dur={dur:.1f}s gen={time.time()-t1:.0f}s", flush=True)
    # Truncation guard: cloned pace is ~3.5 words/s, so anything under
    # 0.15s/word means lines were dropped -- fail loud, do not ship.
    assert dur >= len(text.split()) * 0.15, f"{name} truncated? dur={dur:.1f}s"
print("ALL DONE", flush=True)
