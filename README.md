# Cherry H3 extend

Four nodes for continuing a MiniMax H3 clip. The prompt, references, guider, and scheduler stay on their normal wires.

| Node | Connect |
|---|---|
| Cherry Save H3 Latent | The sampler's latent output. Decode can follow it. Files go in the output folder under `cherry_h3/`. |
| Cherry Load H3 Latent | That file. Refresh the node list after a new save. |
| Cherry Extend Latent | Model in, model out to the sampler. `new_latent` is the MiniMax H3 Reference to Video latent. `previous_latent` is the loaded clip. |
| Cherry Trim Extend | Decoded frames, and the audio if you have it. Do not trim the saved latent. |

The join is fixed. 39 frames of the previous tail line up with the start of the new clip. The first 22 of those are locked. The next 17 are drawn by the model, with the locked frames in front of them. The 39 frames of audio are locked the whole way. Early locked frames are partly noised so the model does not photocopy them. The frame right at the join is held clean.

Use 141 or 192 frames. The reference node's default 124 is a legal H3 length and is not an exact audio length, so the sound is rounded on every clip.

Trim modes, after decode:

| Mode | Cut |
|---|---|
| first clip | last 17 frames |
| middle | first 22 and last 17 |
| last clip | first 22 |

A long chain of extends will drift in color and detail. These nodes are the next clip.
