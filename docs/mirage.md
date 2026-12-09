# Mirage integration (verified)

These details were read from the installed `cactus-compute` 4.3.1 wheel and
confirmed by running inference locally, not taken from examples.

## Package

```bash
pip install -U cactus-compute   # 4.3.1 at the time of writing
```

`import cactus` → `cactus.__version__ == "4.3.1"`.

## Files that matter

`models/v1/cactus/` contains:

| File | Size | Role |
| --- | --- | --- |
| `mirage.cact` | 21,611,043 bytes | The archive the runtime loads |
| `config.json` | 1,430 bytes | Architecture metadata |
| `mirage.safetensors` | ~216 MB | Float checkpoint, **not used by the runtime** |

`Mirage(weights=...)` opens the file and hands its bytes to
`cactus_load`, so the loadable artefact is the `.cact` archive. The safetensors
checkpoint is not needed for inference, so it is not downloaded here.

Pinned SHA-256 for `mirage.cact` (matches `cactus.agent.fetch.MODEL_SHA256`):

```
4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237
```

## API

```python
import cactus

mirage = cactus.Mirage(weights="models/v1/cactus/mirage.cact")
result = mirage.describe(
    rgb_uint8_array,                      # or a path, bytes, or PIL image
    options={
        "sections": ["scene", "objects"],
        "fields": ["bbox", "score", "position"],
        "conf": 0.35,
        "max_objects": 12,
    },
)
```

Measured locally: first load ~9.7 s (it also fetches the pinned `libcactus`
engine for macOS arm64 on first use), `describe` ~0.26 s on a 512 px frame.

Accepted `mask_format` values are `largest`, `merged`, `polygons`, `bitmap`.
Any other value raises `RuntimeError: invalid options`.

### Structured extraction

```python
mirage.extract(image, {"setting": {"enum": ["classroom", "office", "other"]}})
```

Returns:

```json
{"form": {"setting": {"value": null, "probabilities": {"classroom": 0.05, "...": 0.57}}}}
```

Field kinds are `enum`, `count`, `box` and `text`; `{"type": "choice"}` is
rejected by the engine. When `value` is null, the highest-scoring label
(excluding `"-"`) is used.

## Object boxes

`describe` returns `objects` entries shaped like:

```json
{"id": 2, "name": "man", "bbox": [91, 43, 845, 970],
 "score": 0.849, "position": "center",
 "description": {"expression": "smiling"}}
```

`bbox` is **`[x1, y1, x2, y2]` in thousandths of the submitted frame**: a
512×639 input produced `x2 == 1000` and `y2 == 970`, never pixel values.
`src/detections.py::from_mirage` converts and clips them to the live frame, and
`draw_objects` draws them in cyan. The phone detector's boxes are drawn in red.

`options={"conf": ..., "max_objects": ...}` was verified to change the result:
the same frame returned 7 objects at default settings and 14 with
`conf: 0.1, max_objects: 25`.

## What Mirage is used for here

`src/mirage_engine.py` samples a downscaled frame every `mirage_interval`
seconds on a daemon thread and reports the scene, an enum scene label, visible
people and object boxes. It is context for the operator; phones are confirmed
by the dedicated `models/v1/best.pt` model instead.

It is **not** a drowsiness detector: Cactus documents that Mirage does not see
faces, gestures or actions, so face questions are answered from wording alone.
The drowsiness decision uses MediaPipe eye geometry only.
