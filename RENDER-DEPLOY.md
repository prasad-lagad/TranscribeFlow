# Deploy TranscribeFlow on Render Free

1. Upload the contents of this folder to the root of your GitHub repository (Dockerfile and render.yaml must be at repository root).
2. In Render Dashboard choose New → Blueprint, connect the repository, and apply the blueprint.
3. Wait for build/deploy and open the generated onrender.com URL.

## Demo limitations
- Whisper and BART are disabled: uploaded audio returns sample transcript/summary, not real transcription.
- Render Free web services have 512 MB RAM, sleep after 15 minutes idle, and use ephemeral filesystems. SQLite accounts may disappear after restart, spin-down, or redeploy.
- Do not use real passwords or sensitive information.
- Translation requires public third-party services and may be temporarily rate-limited.
