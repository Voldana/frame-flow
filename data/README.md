# Video files

Generated and processed videos go here. This folder is git-ignored apart from this file.

FrameFlow reads and writes raw Annex-B elementary streams; the codec comes from the extension:

- H.264: `.h264`, `.264`
- HEVC: `.hevc`, `.h265`, `.265`

Make a test clip without downloading anything:

```
frameflow generate data/test_1080p.h264 --size 1920x1080 --frames 600
```

Raw streams play in VLC (`vlc data/test_1080p.h264`) and ffplay (`ffplay data/test_1080p.h264`). To use your own
video, extract its stream without re-encoding: `ffmpeg -i clip.mp4 -c:v copy -bsf:v h264_mp4toannexb clip.h264`.
