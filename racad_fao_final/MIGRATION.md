# Migration note: sequence representation

The CAD representation now follows the paper's token format.

## Canonical format

```text
line,x0,y0 <curve_end>
arc,x0,y0,x1,y1 <curve_end>
circle,x0,y0,x1,y1,x2,y2,x3,y3 <curve_end>
...
<loop_end>
<face_end>
<sketch_end>
add,<17 params> <extrude_end>
```

Rules:

- A curve stores only its start and intermediate control points.
- Its endpoint is the start point of the next curve.
- The last curve of a loop ends at the first curve's start.
- `<loop_end>` closes a loop; `<face_end>` closes a face; `<sketch_end>` closes a sketch.
- The first loop of a face is the outer boundary; later loops are holes.
- `add / cut / intersect` are followed by exactly 17 quantized parameters.
- All numeric parameters are 6-bit values in `[0, 63]`.

## Migrated files

- `racad/schema.py`
- `racad/parsing.py`
- `racad/sequence/executor.py`
- `racad/prompts.py`
- `racad/agent/racad_loop.py`
- `racad/rewards/cad_reward.py`
- `racad/data/build_dataset.py`
- `tests/test_smoke.py`
- `data/manifest.example.jsonl`
- `README.md`

## Old-to-new mapping

| Old | New |
|---|---|
| `CADProgram` | `CADSequence` |
| `Sketch.loops` | `Sketch.faces -> Face.loops` |
| `Loop.edges` | `Loop.curves` |
| `Line.p0/p1` | `Line.x0/y0` + implicit next start |
| `Arc.p0/p1/center` | `Arc.x0/y0/x1/y1` + implicit next start |
| `Circle.center/radius` | `Circle` 4 quantized points |
| `Extrude.distance/operation` | `Extrusion` 17 parameters |
| JSON program extraction | sequence text extraction |
| `train.jsonl` `program` field | `train.jsonl` `sequence` field |

## Remaining uncertainty

The exact numeric inverse of the 6-bit quantization is not specified in the
provided excerpt. `executor.py` uses a single documented dequantizer for both
GT and prediction, so the reward is internally consistent. Replace that section
when the authors' mapping is available.
