# Cherry H3 extend

Four nodes for continuing a MiniMax H3 clip. The prompt, references, guider, and scheduler stay on their normal wires.

| Node | Connect |
|---|---|
| Cherry Save H3 Latent | The sampler's latent output. Decode can follow it. Files go in the output folder under `cherry_h3/`. |
| Cherry Load H3 Latent | That file. The filename output is the same path with `.safetensors` removed. Refresh the node list after a new save. |
| Cherry Extend Latent | Model in, model out to the sampler. `new_latent` is the MiniMax H3 Reference to Video latent. `previous_latent` is the loaded clip. |
| Cherry Trim Extend | Decoded frames, and the audio if you have it. Do not trim the saved latent. |

**Cherry Extend Latent** and **Cherry Trim Extend** both have an overlap dropdown. Set them to the same value. 39 is the default.

| Overlap | Copied onto the new clip | Left for the model | Audio |
|---|---|---|---|
| 5 | 5 | 0 | rounded |
| 22 | 22 | 0 | rounded |
| 39 | 22 | 17 | exact |
| 56 | 22 | 34 | rounded |

Early copied frames are partly noised so the model does not photocopy them. The frame at the join is held clean. The audio lock covers the whole window.

Use 141 or 192 frames. The reference node's default 124 is a legal H3 length and is not an exact audio length, so the sound is rounded on every clip. The clip has to be at least as long as the overlap you pick.

Trim modes, after decode. The numbers below are for overlap 39. Other overlaps cut the copied count off the front and the empty count off the end.

| Mode | Cut |
|---|---|
| first clip | the empty tail |
| middle | the copied start and the empty tail |
| last clip | the copied start |

A long chain of extends will drift in color and detail. These nodes are the next clip.
