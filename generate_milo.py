"""Milo narration on GitHub runner: Chatterbox locked settings
(exaggeration 0.45, cfg 0.5, temp 0.7). Voice ref decrypted from voice.enc
by workflow (secret EP4_AES_KEY), never committed plain.
Segments: manager line whispered (lower exaggeration), beat before final line
inserted in assembly step of workflow."""
import os, time
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import torch
torch.set_num_threads(os.cpu_count() or 4)
from chatterbox.tts import ChatterboxTTS
import soundfile as sf

SEGMENTS = [
    ("a_main", 0.45,
     "Milo sipped coffee in a glass elevator, reading page twelve. "
     "When suddenly the cable snapped, dropping eleven strangers forty floors. "
     "Everyone screamed. Milo looked for one thing: a soft landing. "
     "The fountain below was tiny. Then everything went black. "
     "He woke in it with one wet sock and a bent spoon. The manager whispered,"),
    ("b_manager", 0.25,
     "Keep that spoon. One day, it'll pay for this building."),
    ("c_main", 0.45,
     "Milo was the safest dangerous man alive. It would not be his last inspection. "
     "One year later, he rode the tallest Ferris wheel, coffee in hand. "
     "When suddenly a bolt popped, freeing the wheel and twenty-three riders. "
     "It rolled through the fair and market, then splashed into the river. "
     "Everyone was soaked. Milo had one damp cuff. "
     "Five years later, he crossed a mountain dam, eating a sandwich. "
     "When suddenly the alarm rang and the concrete cracked open. "
     "Workers ran. Milo surfed a door past rooftops and a church bell. "
     "He landed on a picnic blanket, sandwich dry. "
     "Fifteen years later, Milo finally listened to the manager. "
     "He took the bent spoon to an auction house. "
     "The auctioneer went silent. A collector raised one finger. \"Sold.\""),
    ("d_final", 0.45, "Four million."),
]

model = ChatterboxTTS.from_pretrained(device="cpu")
_orig = model.t3.inference
def _inference(*args, **kw):
    kw["max_new_tokens"] = 3000
    return _orig(*args, **kw)
model.t3.inference = _inference
os.makedirs("out", exist_ok=True)
for name, exag, text in SEGMENTS:
    t1 = time.time()
    wav = model.generate(text, audio_prompt_path="my_voice_ref_30s.wav",
                         exaggeration=exag, cfg_weight=0.5, temperature=0.7)
    sf.write(f"out/{name}.wav", wav.squeeze(0).numpy(), model.sr)
    print(f"SAVED {name} dur={wav.shape[-1]/model.sr:.1f}s gen={time.time()-t1:.0f}s", flush=True)
