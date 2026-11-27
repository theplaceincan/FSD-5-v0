# 08 — The FSD-5 network

Code: `fsd5/brain/preprocess.py`, `fsd5/brain/model.py`. Tests: `tests/test_phase3.py`.

## 1. What a neural network is

A neural network is a function with millions of adjustable numbers (**weights**):

```
Plan = f(images, speed ; weights)
```

At first the weights are random, so the output is garbage. **Training** (doc 09) adjusts
the weights, a tiny bit at a time, until the output matches the expert's Plan on tens of
thousands of examples. "Learning" just means finding good values for those numbers.

The network is built from simple layers stacked in sequence. Each layer is a small, easy
function. Stacking them gives a function powerful enough to go from pixels to a driving plan.

## 2. Input

### Crop the sky (`crop_top`)
In our flat world everything above the horizon is sky, which carries no driving information.
The horizon row is where camera rays are level (doc 05):

```
v_horizon = cy - fy · tan(pitch) = 60 - 80 · tan(8°) ≈ 48.8      (sedan camera)
```

We keep rows from `floor(48.8) - 8 = 40` downward, giving an image of **80 × 160** instead of
120 × 160. The 8 rows above the horizon keep distant road visible, and will matter for seeing
cars in Phase 4. This saves a third of the computation for free.

### Stack 3 frames (`FRAME_OFFSETS = (-4, -2, 0)`)
One photo can't show motion. Is the car drifting left, or just angled? How fast is the road
sliding past? Comparing frames from 0.2 s ago, 0.1 s ago and now answers that.
- Each RGB frame has 3 channels, so 3 frames give **9 channels**. The network's first layer
  sees all 9 at once and can compute differences between frames. This is called **early fusion**.
- At the start of a drive there is no history, so the oldest available frame is repeated
  (`stack_indices`). That looks like "no motion yet", which is true for a just-started car.
- The alternative is to process each frame separately and combine them with a recurrent
  network (GRU) or a Transformer. That's more powerful over long time spans, but it is slower
  and harder to train. Early fusion is the standard starting point (e.g. the Atari DQN network
  stacked 4 frames).

### Channels-first and pixel scaling
PyTorch convolutions expect `(channels, height, width)`, so `prepare_frame` transposes
`(H, W, 3) → (3, H, W)`. Inside `forward`, pixels become `(x/255 - 0.5)/0.25`, which is
roughly -2 to +2 and centred on 0. Gradient descent works best when inputs are near zero and
about unit-sized. If inputs were 0..255, the first layer's gradients would be about 255 times
larger than the rest of the network's.

**One shared file.** The trainer and the driver both use `preprocess.py`. If they prepared
images differently (a different crop, a different frame order), the network would still
output numbers, just wrong ones, and nothing would crash. This is called
**training/serving skew**, and it is one of the most common real-world ML bugs.

## 3. Convolutions: how the network sees

A **convolution** slides a small grid of weights (a *kernel*, e.g. 5×5) across the image.
At each position it multiplies the kernel by the pixels under it and sums the products:

```
out[c_out, i, j] = bias[c_out] + Σ_{c_in} Σ_{a,b} W[c_out, c_in, a, b] · in[c_in, s·i + a - p, s·j + b - p]
```

- One kernel produces one output **channel**, a "feature map" showing *where* the pattern
  the kernel detects appears. With 24 kernels you get 24 feature maps.
- The same kernel is used at every position (**weight sharing**). A lane line looks like a
  lane line whether it is on the left or the right of the image, so this saves a huge number
  of weights compared with connecting every pixel to every output.
- **Stride** `s`: how far the kernel moves each step. `s = 2` halves the width and height.
- **Padding** `p = k // 2`: zeros are added around the border so edge pixels are covered too.
- Output size: `out = floor((in + 2p - k) / s) + 1`.

What gets learned (this emerges from training; nobody programs it): early layers respond to
edges and colour changes; middle layers to line segments and lane markings; deep layers to
the layout of the road.

### The FSD-5 backbone

| block | kernel / stride | channels | output (sedan) | weights |
|---|---|---|---|---|
| input | | 9 | 9 × 80 × 160 | |
| 1 | 5×5 / 2 | 24 | 24 × 40 × 80 | 9·24·25 = 5,400 |
| 2 | 5×5 / 2 | 36 | 36 × 20 × 40 | 24·36·25 = 21,600 |
| 3 | 5×5 / 2 | 48 | 48 × 10 × 20 | 36·48·25 = 43,200 |
| 4 | 3×3 / 1 | 64 | 64 × 10 × 20 | 48·64·9 = 27,648 |
| 5 | 3×3 / 2 | 64 | 64 × 5 × 10 | 64·64·9 = 36,864 |

The channel widths (24, 36, 48, 64, 64) follow NVIDIA's PilotNet (Bojarski et al., 2016,
"End to End Learning for Self-Driving Cars").

**Receptive field.** Each output of block 5 is influenced by a 61×61-pixel patch of the
input. Each layer adds `(k - 1) × jump`, where *jump* is the product of all earlier strides:
5 → 13 → 29 → 45 → 61. So each final feature "sees" a big chunk of the road.

### Each block = Conv → BatchNorm → ReLU (`conv_block`)
- **ReLU** `max(0, x)`: the non-linearity. Without it, stacking layers is pointless,
  because a chain of linear functions is still one linear function.
- **BatchNorm**: for each channel, subtract the batch mean and divide by the batch standard
  deviation, then apply a learned scale `γ` and shift `β`. It keeps the numbers flowing
  through the network well-scaled, which makes training faster and less sensitive to the
  learning rate. During training it also keeps running averages of the mean and std, which
  are used instead at drive time (`model.eval()`). That's why the trainer switches between
  `model.train()` and `model.eval()`. Convolutions before BatchNorm have `bias=False`, because
  `β` already does that job.

## 4. The head: from features to a Plan

1. **Squeeze** the 64 feature maps to 32 with a **1×1 convolution** (a 6th conv block with
   kernel size 1). At every location it mixes the 64 channels into 32 new ones. It keeps
   *where* things are and halves *how much* is passed on.
2. **Flatten** the 32 × 5 × 10 feature maps into 1,600 numbers.
3. **Add two scalars:** the car's speed and the posted **speed limit**, each divided by the car's
   top speed. The image shows the road, the speed says how fast the scene is moving, and the
   limit says how fast it may go. Together they let the network *choose* its target speed:
   at the limit on a straight, slower before a bend it can see coming.
4. **Fully-connected layers** 1,602 → 256 → 17. Every input connects to every output:
   `y = W x + b`, then ReLU and dropout after the first layer.
5. The **17 outputs** are 8 waypoints × (x, y), plus the target speed.

**Dropout (30%)**: during training, a random 30% of the 256 hidden values are set to zero each
step (and the rest scaled up by 1/0.7). The network can't rely on any single feature, which
reduces **overfitting** (memorizing training images instead of learning roads). It is turned
off at drive time.

### Parameter count

```
convs 135,184  +  1x1 squeeze 2,112  +  fc 410,368 + 4,369  =  552,033
```

That's about 0.55 million weights, or 2.2 MB of float32. Most of them are still in the first
fully-connected layer (1,602 × 256). That is typical: convolutions are cheap in weights
because of weight sharing.

**Why it shrank (v1 → v2).** The first network had no squeeze layer and a 3,201 → 256 → 128 → 17
head: 989,985 weights, 820,000 of them in that first layer. It overfit after 2 epochs (doc 10).
The first fully-connected layer is where a network can most easily memorize ("this exact
pattern of features means this exact answer"), so that's where the capacity was cut, by 50%.
Fewer weights means less room to memorize, so the network is pushed to find rules that hold
for every road.

## 5. Normalized outputs (`encode_targets`, `decode`)

The labels have very different scales. Waypoint x ranges from 2 to 17 m, waypoint y is
usually within ±3 m, and speed is 0 to 18 m/s. If the network predicted raw metres, the
loss would be dominated by whichever numbers are largest. So each label is normalized:

```
waypoints:     (wp - mean) / std      mean and std per waypoint and coordinate, from the TRAINING set
target speed:  v / max_speed
```

The network learns to output these normalized numbers, and `decode` converts back to
metres. `wp_mean` and `wp_std` are stored with `register_buffer`. That makes them part of the
model's saved state (they go into the checkpoint) without being trainable weights, so a
checkpoint is self-contained.

## 6. Checkpoints (`save_checkpoint`, `load_checkpoint`)

A `.pt` file holds the weights, the buffers, the `ModelConfig`, the camera it was trained
for, and training info. `torch.load(..., weights_only=True)` refuses to run any code hidden
in the file. Ordinary pickle files can execute arbitrary code when loaded, so this is the
safe way to load models.

The driver **refuses to load** a checkpoint trained for a different camera
(`test_driver_refuses_wrong_camera`). A network trained on a sedan's camera at 1.3 m height
has learned what roads look like *from there*. An RC car's camera at 0.15 m sees a
completely different picture.

## Rebuild-from-scratch checklist

1. `crop_top`, `prepare_frame`, `stack_indices`.
2. `conv_block`, 5 blocks, flatten size by pushing a dummy tensor through.
3. 1×1 squeeze, then the head with speed and speed limit concatenated; 17 outputs.
4. Normalization buffers, `encode_targets`, `decode`.
5. Test: output shapes, encode/decode round trip, can it overfit one batch?
