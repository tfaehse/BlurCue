# Media fixtures

Small, deterministic, non-private synthetic clips used by the media, geometry,
and failure-handling tests. All content is FFmpeg `testsrc2` / `sine` lavfi
output — no real footage, safe to commit.

## Toolchain used

- FFmpeg **8.1** (Homebrew, Apple clang 17.0.0), `/opt/homebrew/bin/ffmpeg`
- Encoders: libx264, native AAC, mpeg2video
- All encodes run with `-fflags +bitexact -flags:v +bitexact -flags:a +bitexact`
  so no encoder version strings are embedded in the files.

## Reproduction

Run the commands below from this directory. On the same FFmpeg build the
output is **byte-identical across runs** (verified twice on 2026-11-08;
SHA-256 below). On a different FFmpeg build, byte equality is *not*
guaranteed — regenerate the whole set together and re-pin the hashes.

### (a) cfr30_silent.mp4

640x360, 30 fps CFR, 90 frames, H.264, no audio, keyint 30.

```
ffmpeg -y -hide_banner -loglevel error \
  -f lavfi -i "testsrc2=size=640x360:rate=30:duration=3" \
  -frames:v 90 -an \
  -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p -x264-params "keyint=30:min-keyint=30" \
  -flags:v +bitexact -fflags +bitexact \
  cfr30_silent.mp4
```

### (b) cfr59_94_one_audio.mp4

320x180, 60000/1001 fps, 96 frames, one AAC 48 kHz mono audio stream,
video time_base 1/60000.

```
ffmpeg -y -hide_banner -loglevel error \
  -f lavfi -i "testsrc2=size=320x180:rate=60000/1001" \
  -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=2" \
  -frames:v 96 -shortest \
  -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p -x264-params "keyint=60:min-keyint=60" \
  -c:a aac -b:a 96k \
  -flags:v +bitexact -flags:a +bitexact -fflags +bitexact \
  cfr59_94_one_audio.mp4
```

### (c) vfr_two_audio.mp4

320x180, variable frame timestamps: alternating deltas of 833 and 1167 ticks
at 1/30000 (nominal 30 fps average, non-uniform), 60 frames, **two** AAC audio
streams (330 Hz and 550 Hz). The `settb=1/1000000` plus `-enc_time_base 1/30000`
combination is required — without it libx264 re-quantizes the timestamps onto
the 1/30 grid and the clip silently becomes CFR (observed on FFmpeg 8.1).

```
ffmpeg -y -hide_banner -loglevel error \
  -f lavfi -i "testsrc2=size=320x180:rate=30:duration=2" \
  -f lavfi -i "sine=frequency=330:sample_rate=48000:duration=2" \
  -f lavfi -i "sine=frequency=550:sample_rate=48000:duration=2" \
  -filter_complex "[0:v]settb=1/1000000,setpts='floor(N/2)*66666+mod(N,2)*27777'[v]" \
  -map "[v]" -map 1:a -map 2:a \
  -enc_time_base 1/30000 \
  -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p -video_track_timescale 30000 \
  -c:a aac -b:a 96k \
  -flags:v +bitexact -flags:a +bitexact -fflags +bitexact \
  vfr_two_audio.mp4
```

### (d) rot90.mp4

640x360 coded geometry with **display rotation metadata 90°** (Display Matrix
side data). White 96x96 marker at coded top-left, black 96x96 marker at coded
bottom-right. Verification: decode with rotation ignored gives white at
(0,0) and black at (634,354) in 640x360 coded pixels; a correct
rotation-aware consumer displays 360x640 with the white marker at the
bottom-left. Do not use red/blue markers — testsrc2's own colour bands
swallow them.

```
ffmpeg -y -hide_banner -loglevel error \
  -f lavfi -i "testsrc2=size=640x360:rate=30:duration=2" \
  -vf "drawbox=x=0:y=0:w=96:h=96:color=white@1:t=fill,drawbox=x=544:y=264:w=96:h=96:color=black@1:t=fill" \
  -frames:v 60 -an \
  -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p \
  -flags:v +bitexact -fflags +bitexact \
  rot90_base.mp4

ffmpeg -y -hide_banner -loglevel error \
  -display_rotation 90 -i rot90_base.mp4 \
  -c copy -flags:v +bitexact -fflags +bitexact \
  rot90.mp4

rm -f rot90_base.mp4
```

### (e) bframes.mp4

640x360, 30 fps, 120 frames, H.264 with 3 B-frames, GOP 12, scenecut off
(verified: 59 B-frames in the first 100 decoded frames).

```
ffmpeg -y -hide_banner -loglevel error \
  -f lavfi -i "testsrc2=size=640x360:rate=30:duration=4" \
  -frames:v 120 -an \
  -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p \
  -x264-params "bframes=3:keyint=12:min-keyint=12:scenecut=0" \
  -flags:v +bitexact -fflags +bitexact \
  bframes.mp4
```

### (f) damaged.mp4

First 60% of bytes of `cfr30_silent.mp4`. The moov atom is missing, so a
correct decoder fails loudly instead of reporting success.

```
SZ=$(stat -f %z cfr30_silent.mp4)
head -c $(( SZ * 6 / 10 )) cfr30_silent.mp4 > damaged.mp4
```

ffprobe: `moov atom not found` / `Invalid data found when processing input`.

### (g) unsupported_codec.mkv

MPEG-2 video in Matroska — outside the product's supported decode profile;
must produce an explicit unsupported-codec error, not a crash.

```
ffmpeg -y -hide_banner -loglevel error \
  -f lavfi -i "testsrc2=size=320x180:rate=30:duration=2" \
  -c:v mpeg2video -q:v 5 -pix_fmt yuv420p \
  -flags:v +bitexact -fflags +bitexact \
  unsupported_codec.mkv
```

## SHA-256 (FFmpeg 8.1, macOS arm64)

```
e9571b1a74c3fd514b1b93eeee03251384624186b50f345444b90a2b1b06b7c2  bframes.mp4
f40b990fb2a6a2f69154426f8966aaf59a55b78be730630e16dbade791f640fb  cfr30_silent.mp4
d626fef6d1c25aa9a2965fb5bd89625d879002aed058c76db3cf6291bf8ef799  cfr59_94_one_audio.mp4
dd141a05dfa1f6fcca3dd6e869d3c324cb77a00eb1895c5962946144279f91b4  damaged.mp4
6146aebb33efcdcc595e4a8f16308dfcd9f82429a3625d517fc3a77f534355de  rot90.mp4
f8a0c21d56a44c64dbb38399e5a24a7428e7a3b9796829eef54789c68992de2e  vfr_two_audio.mp4
39a893c49f0b44020966c8e0615c698547b5d77fb647647786aaa991f2b2c718  unsupported_codec.mkv
```

## Probe summary (ffprobe, 2026-11-08)

| file | video | fps | frames | audio | notable |
|---|---|---|---|---|---|
| cfr30_silent.mp4 | h264 640x360 | 30/1 | 90 | none | tb 1/15360 |
| cfr59_94_one_audio.mp4 | h264 320x180 | 60000/1001 | 96 | 1x aac 48kHz | tb 1/60000 |
| vfr_two_audio.mp4 | h264 320x180 | ~30 avg (1800000/59833) | 60 | 2x aac 48kHz | alternating 833/1167 tick deltas |
| rot90.mp4 | h264 640x360 | 30/1 | 60 | none | Display Matrix rotation=90 |
| bframes.mp4 | h264 640x360 | 30/1 | 120 | none | bframes=3, GOP 12 |
| damaged.mp4 | — | — | — | — | truncated, no moov atom |
| unsupported_codec.mkv | mpeg2video 320x180 | 30/1 | 60 | none | Matroska, unsupported codec |

### occluding_plate.mp4

640x360, 30 fps CFR, 105 frames, H.264. A red plate slides behind a gray
vehicle (frames 30–79 inclusive — longer than the shipped 45-frame recovery
gap) and reappears continuing its trajectory. Generated by
`tools/demo/make_occlusion_clip.py`; the paired scripted DETECTOR trace is
`tests/fixtures/traces/occluding_plate.json`
(`generate_occlusion_trace.py`). Both are deterministic; the detector input
for acceptance runs comes from the trace via `BLURCUE_SCRIPTED_TRACE`.
