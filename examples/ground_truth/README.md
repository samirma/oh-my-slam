# Ground truth for the evaluator

`tools/evaluate/evaluate.py` reads `office_sequence.json` in this folder. The file says what
changed while `examples/office_sequence/` was captured, for the metric `update.later_wins`
(`specs/evaluation.md`), and how the sequence is split into several updates.

```json
{
  "kind": "map_update",
  "sequence": "office_sequence",
  "absent": [
    {"label": "cup",
     "seen_in": {"20260929_122226.jpg": [0.29, 0.42, 0.42, 0.59],
                 "20260929_122229.jpg": [0.81, 0.43, 0.95, 0.66]}}
  ],
  "splits": [[4, 4, 5], [6, 7]]
}
```

* `absent` lists the objects that were in the scene early in the sequence and are gone later. The
  evaluator reads each one's `label`: the object must end `struck`, and the others keep their ids
  and boxes. Without the file no object is expected to go.
* `splits` lists the ways the sequence is sent over several updates (`POST
  /api/maps/{name}/updates`), each the number of images per update, in name order.
* `kind`, `sequence` and `seen_in` are notes for people: the evaluator does not read them.
  `seen_in` gives the object's region in the images that show it: `[x0, y0, x1, y1]` as shares of
  the image width and height (y down).
