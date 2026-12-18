# Episode 4 public-safe package — instructions

Why: private-repo Actions are billing-blocked; public-repo standard runners
are free. The cloned-voice reference must never be public in plain form, so
it ships only as `voice.enc` (AES-256-CBC, PBKDF2 600,000 iterations, salted).
Narration and render-chunk artifacts are also uploaded encrypted only,
because artifacts of a public repo are publicly downloadable. Only the final
assembled video (made for YouTube) is public.

Note: narration wavs from the private repo cannot be moved here (they only
exist as private-repo artifacts), so this workflow regenerates narration
from the encrypted voice ref, then processes + renders + assembles in ONE run.

## Files to upload (repo root, public repo named 19781234roland)
From `public-safe/upload/`:
- `voice.enc` (encrypted voice ref — safe to be public)
- `generate_chunk.py`, `process_chunk.py`, `chunks.json`
- `render-package.zip.part-00` (scene/shells/evidence clips, no audio)
- `.github/workflows/ep4-public.yml`

NEVER upload `public-safe/KEY-LOCAL-ONLY.txt`. It stays local (chmod 600).

## Secret (user must set — key never goes in repo, chat logs, or workflow)
1. GitHub repo → Settings → Secrets and variables → Actions → New repository secret
2. Name: `EP4_AES_KEY`
3. Value: the single line in `KEY-LOCAL-ONLY.txt` (parent gives it to the
   user privately; user pastes it into GitHub themselves — do not send the
   key through a browser worker if avoidable)
4. GitHub masks the secret in logs; workflow never prints it.

## Run
Actions → ep4-public → Run workflow → chunks = all.
Stages: narration (15 parallel, decrypt voice, generate, loudnorm/whisper,
encrypt artifact) → render (15 parallel, decrypt, render, encrypt artifact)
→ assemble (decrypt, concat/compress <110MB, gofile, branch `ep4-final`
with parts + RESULT.md + qc-sheet).
Test first with chunks = 01 if desired (assemble only runs on all).

## After the run
- Download parts from branch `ep4-final`, reassemble, verify sha256 vs RESULT.md.
- Final video to user for check before scheduling Dec 21, 3:30 PM Pacific.
- Optional cleanup: delete the public repo / rotate key after Episode 4.
  Encrypted artifacts expire in 3 days; final artifact in 7.
- If key is ever exposed: treat voice ref as public, generate a new key and
  re-encrypt before any further public run.
