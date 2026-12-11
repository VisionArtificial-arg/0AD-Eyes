# Configuration

Every tuning value in the perception layer — thresholds, palettes, HSV windows,
kernel sizes, layout fractions, FPS, accuracy targets — is read from a single typed
config tree. Nothing needs a code change to retune; you edit a JSON file, set an
environment variable, or both.

- The **types** live in `application/settings.py` (`Config` and its sections) — pure
  `pydantic` value objects, no I/O, no OpenCV. They are **defaultless**: every field is
  required and carries only its validation range. There are no tuning values buried in
  the code.
- The **default values** all live in one place — the generator
  `interface/default_config.py::default_config()`. It is the single source of truth for
  "the defaults", surfaced to you through the `config` CLI commands (below) so you never
  read source to discover a default.
- The **loader** lives in `infrastructure/config` (`load_config` / `save_config`).
  `load_config` layers a file and env onto a supplied *base* config (the CLI injects the
  generated defaults as that base).
- The full default tree, expanded, is [`docs/config.example.json`](./config.example.json).
  It is generated from `default_config()` and kept in sync by a snapshot test, so it is
  always an accurate, copy-pasteable template — or regenerate it yourself with
  `zero-ad-eyes config init`.

## The `config` commands

The defaults are data, not code — inspect and generate them without opening a source file:

```bash
zero-ad-eyes config init [PATH]      # write the default config (default: config.json)
zero-ad-eyes config init --force     #   overwrite an existing file
zero-ad-eyes config show             # print the effective config as JSON (defaults)
zero-ad-eyes config show --config my.json   # ... defaults + your file + ZAE_* env
zero-ad-eyes config validate my.json # check a file against the schema (exit != 0 on error)
```

`config init` gives you the whole tree to edit down; `config show` prints exactly what a
run would use after layering; `config validate` fails loudly on a typo'd key or an
out-of-range value before you depend on it.

## Precedence

Lowest to highest:

```
generated defaults (base)   <   JSON file   <   environment variables
```

Anything you don't set keeps its generated default. You never write the whole tree —
only the leaves you want to change. With no `--config` and no env overrides, a command
runs on the generated defaults held in memory; nothing is written to disk unless you ask
(`config init`).

## Using a config file

Point any command at a file with `--config`:

```bash
zero-ad-eyes run   --recording path/to/frames --config my.json
zero-ad-eyes eval  --recording path/to/frames --engine-export gt.json --config my.json
zero-ad-eyes bench --recording path/to/frames --config my.json
```

A **partial** file is the norm — deep-merged onto the defaults:

```json
{
  "thresholds": { "tracking_mota_target": 0.8 },
  "minimap":    { "fog": { "visible_min": 160.0 } },
  "perception": { "ownership_min_fraction": 0.05 },
  "hud":        { "ocr_config": "--psm 6" }
}
```

Only `tracking_mota_target`, `minimap.fog.visible_min`, `perception.ownership_min_fraction`
and `hud.ocr_config` change; every other value stays at its documented default.

## Using environment variables

Any single leaf is overridable without a file. Prefix `ZAE_`, and use `__` (double
underscore) for each level of nesting — matching the JSON path:

```bash
ZAE_THRESHOLDS__TRACKING_MOTA_TARGET=0.8 \
ZAE_MINIMAP__FOG__VISIBLE_MIN=160 \
ZAE_PERCEPTION__OWNERSHIP_MIN_FRACTION=0.05 \
zero-ad-eyes eval --recording frames --engine-export gt.json
```

Env vars win over the file, so they are handy for one-off experiments and CI overrides
on top of a committed base config. Values are JSON-decoded (`0.8` → float, `true` →
bool, `"--psm 6"` → string).

## The sections

| Section | Covers |
|---|---|
| `thresholds` | NF3 accuracy targets (HUD error, mAP, ownership, MOTA) + eval IoU; the single home the ML8 harness derives from |
| `paths` | recordings / calibration directories |
| `overlay` | debug-overlay colours, fonts, sizes (X1) |
| `perception` | ownership palette (E3), `ownership_min_fraction`, optional debug `detect_resources` + `resource_cues` (legacy E6a), `health` (E4), `state` selection/construction/garrison cues (E5) |
| `minimap` | palette (D2), `world_extent` (D6), `fog` (D4), `blips` (D2), `territory` (D3), `viewport` (D5), `disc_shape` (D1), `region_confidence` |
| `hud` | top-bar + selection sub-region fractions (C1–C5), `ocr_config` (Tesseract mode) |
| `tracking` | IoU tracker (`iou_threshold`, `min_hits`, `max_staleness`, `decay`) + event thresholds (`combat_drop`, `depletion_health`) |
| `preprocessing` | HUD / scene chain parameters (CLAHE, blur, bilateral) |
| `calibration` | HUD region `ratios`, UI-scale bounds, self-check thresholds, `persist_profiles` (EPIC B; B3 cross-session reuse) |
| `perf` | NF1/NF2 targets (`latency_target_ms`, `throughput_target_fps`) |
| `pipeline` | `recalibrate_interval` (frames between B4 self-checks) |
| `acquisition` | offline replay (`offline_fps`, `image_extensions`) + live capture (`live_monitor`, `live_fps`, `capture_backend`, `wgc_cursor`, `live_decoupled`) + `--record` encoding (`record_encoder`, `record_fourcc`, `record_ffmpeg_path`, `record_ffmpeg_args`) |
| `geometry` | camera projection (`camera_error_tolerance`) + fusion (`fusion_agreement_scale`, `fusion_match_radius`) |

## Recipes

**Retune the enemy player colour** (e.g. a colour-blind palette). Ownership is a
nearest-HSV-window match; override the `enemy` colour's bands:

```json
{
  "perception": {
    "ownership_palette": { "colors": [
      { "name": "blue",   "ownership": "self",  "bands": [ { "h_lo": 100, "h_hi": 130, "s_lo": 70, "s_hi": 255, "v_lo": 50, "v_hi": 255 } ] },
      { "name": "orange", "ownership": "enemy", "bands": [ { "h_lo": 11,  "h_hi": 25,  "s_lo": 70, "s_hi": 255, "v_lo": 50, "v_hi": 255 } ] }
    ] }
  }
}
```

Note: a palette override replaces the whole `colors` list (lists are not merged
element-wise), so include every colour you want, not just the changed one. Each HSV
window is required in full — all six of `h_lo`, `h_hi`, `s_lo`, `s_hi`, `v_lo`, `v_hi`
(there are no per-field defaults). Copy a band from `config show` and edit it.

**Tighten the accuracy gate for a run:**

```json
{ "thresholds": { "hud_read_max_error": 0.005, "ownership_accuracy_target": 0.99 } }
```

**Slow an image-folder replay to 10 fps and change the OCR mode:**

```json
{ "acquisition": { "offline_fps": 10.0 }, "hud": { "ocr_config": "--psm 6" } }
```

**Reuse calibration across sessions (B3).** Off by default (no run writes to disk).
Enable the disk-backed profile store; profiles are written to and reused from
`paths.calibration_dir`, keyed by resolution + theme, so a resolution/theme calibrated
once skips first-frame HUD detection on later runs:

```json
{ "calibration": { "persist_profiles": true }, "paths": { "calibration_dir": "calibration" } }
```

## How it maps to the code

Each classical adapter is built from its config section by a `from_settings`
classmethod at the composition root (`interface/cli.py::_build_offline_pipeline`), e.g.
`ClassicalMinimapReader.from_settings(cfg.minimap)`. The pure-data config is rehydrated
into the OpenCV-backed adapter *at that boundary*, so the pipeline itself stays
config-free and the `application` ring never imports OpenCV.

To persist a starting config, dump the defaults and edit down — either via the CLI
(`zero-ad-eyes config init my.json`) or in code:

```python
from zero_ad_eyes.infrastructure.config import save_config
from zero_ad_eyes.interface.default_config import default_config

save_config(default_config(), "my.json")  # then delete everything you don't want to override
```

## Notes / limits

- **Structural constants stay in code** (epsilons, the hue-179 OpenCV ceiling,
  minimum-size guards) — they are correctness invariants, not tuning knobs.
- **CV/model split** is documented in [`vision-boundary.md`](./vision-boundary.md).
  `run` defaults to `--detector stub`: HUD/minimap stay classical, while
  main-viewport entity detections wait for the model adapter. `--detector classical`
  and `perception.detect_resources` are debug fallbacks, not the production path.
  World models are written to JSONL by default; `just run` also records the live
  raw video and sibling overlay video. Use `--output PATH` to choose the world-model
  file and `--stdout` to also mirror them to the terminal.
- **Live capture** (`acquisition.live_*`) drives `zero-ad-eyes run --live`, which builds a
  `ScreenCaptureSource.from_settings(cfg.acquisition)` into the same classical chain as
  `--recording` (needs a display + the `mss` backend to actually grab; runs until `Ctrl-C`
  unless `--frames N` caps it).
  The same live source is used by `zero-ad-eyes calibrate --live`, which previews
  continuous frames so you can freeze the moment you want before drawing each box.
  For a quick smoke check, `zero-ad-eyes run --live --frames 1 --overlay` exercises the
  real capture path and the overlay window on the current desktop session.
- **Geometry / fusion** (`geometry.*`) drives the fusion stage (G4/G5): the pipeline folds
  minimap blips into the tracked entity set via `ClassicalEntityFuser.from_settings(cfg.geometry)`.
  Today it surfaces blips **outside the camera viewport** as their own world-space entities and
  drops in-viewport ones (which would double-count on-screen tracked entities). Full
  screen↔world merge of an on-screen blip with its tracked entity awaits the F1 camera
  projector (no screen→world correspondences exist offline yet); the stage already routes
  through `fuse_entities` with `cfg.geometry`, so that merge activates unchanged once entities
  carry world positions. The deep calibration anchor/agreement constants remain structural.
- The offline pipeline applies **no preprocessing by default**; `preprocessing`
  parameterises the HUD/scene chain factories for when a chain is enabled.

## Windows capture (branch `win/capture-30fps`)

On this branch the live defaults target a Windows machine with an NVIDIA GPU:

- `capture_backend = "wgc"` captures the 0 A.D. window with Windows Graphics Capture: the
  window's own pixels, even when another window covers part of it, and never any window
  drawn on top of it. `wgc_cursor` adds the mouse cursor (off: training frames have none).
- `live_decoupled = true` grabs (and records) on a background thread at `live_fps`; the
  pipeline always takes the newest frame, so a slow model drops frames instead of lagging.
- `record_encoder = "ffmpeg"` pipes raw frames to ffmpeg (`record_ffmpeg_path`, empty for
  the bundled imageio-ffmpeg binary) with `record_ffmpeg_args` (default: near-lossless
  `h264_nvenc`), because a CPU codec cannot keep up with 1080p at 30 fps. Set it to
  `"opencv"` to use `record_fourcc` (e.g. lossless `FFV1`) instead.

## v3 segmentation models (branch `feat/v3-models`)

`segmentation.weights_path` also accepts the checkpoints trained by 0A.DData's
`train_v3.py` (`arch` = `unet_r34` or `segformer_b2`). They need the `v3` extra
(`uv sync --extra gpu --extra v3`). A v3 checkpoint sets its own input size (1280x720)
and normalisation, so `input_height`/`input_width` are ignored for it.

`segmentation.region_max_width` (default 640) is the widest class map the adapter turns
into detections: a larger map is reduced by an integer step (nearest neighbour) first,
because extracting regions from a full 1280x720 map cost about 40 ms a frame.

```bash
ZAE_SEGMENTATION__WEIGHTS_PATH=D:/0ad_dataset/v3/unet_r34/best.pt \
  uv run --extra gpu --extra v3 zero-ad-eyes run --live --detector learned
```
