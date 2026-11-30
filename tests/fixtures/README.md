# Fixtures

Deterministic, commit-able test inputs. Everything in this directory is
synthetic or scripted — no private footage, no model outputs, no dataset
media.

## Layout

| Path | Contents | Used by |
|---|---|---|
| `clips/` | 7 synthetic media files + per-file generation commands and hashes | media/geometry and failure-handling tests |
| `traces/` | scripted detector-trace JSONs (ByteTrack inputs) + generator | box/association tests |

## Trace JSON schema (`traces/*.json`)

Scripted **detector output traces** consumed by the engine as if a detector
had produced them. They exercise the tracker/policy deterministically —
they are NOT ground truth for any detector.

```json
{
  "fps_hint": 30,
  "frame_size": [640, 360],
  "classes": ["face"],
  "frames": [
    { "index": 0,
      "detections": [
        { "rect": [100.0, 148.0, 64.0, 64.0], "class": "face", "score": 0.9 }
      ] }
  ],
  "notes": "human-readable intent and expected behaviour"
}
```

Field semantics:

- `fps_hint` — nominal frame rate for tick/interpolation policies. Never a
  promise about presentation timestamps (the media fixtures cover those).
- `frame_size` — the virtual pixel canvas the rects are expressed in.
- `rect` — `[x, y, w, h]`, top-left origin, **pixels** (not normalized).
- `class` — one of the application class names `bicycle, face, person,
  plate, vehicle` (`models/detection/manifest.toml`).
- `score` — detector-style confidence in `[0, 1]`.
- `frames[].index` — presentation frame index, dense from 0 (missing
  indices would be a fixture bug).
- Frames with `"detections": []` are meaningful: they are the
  detector-empty frames the engine must still tick.

Expected behaviour per trace is in each file's `notes` field. Regenerate
with `python3 tests/fixtures/traces/generate_traces.py` (pure arithmetic,
byte-stable, no dependencies).

## Corpus policy (read before adding anything here)

Private footage and non-redistributable datasets must never be committed or
copied into CI artifacts; every file in this directory must be synthetic or
explicitly licensed for redistribution.
