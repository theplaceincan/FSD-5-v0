# 09 — Training: how the network learns

Code: `fsd5/learn/cache.py`, `fsd5/learn/train.py`, `scripts/train.py`.
Tests: `tests/test_phase3.py`.

```
python scripts/train.py                 # data/full_size_sedan_v1 -> runs/sedan_v1/{best.pt, last.pt, log.csv}
```

## 1. The idea: walk downhill on the error

1. Show the network an example and get its prediction.
2. Measure how wrong it is with a single number, the **loss**.
3. Work out, for *every* weight, which direction would make the loss smaller. That's the
   **gradient**: the partial derivative `∂loss/∂w`.
4. Move every weight a small step that way: `w ← w - lr · ∂loss/∂w`.
5. Repeat hundreds of thousands of times.

`lr` (the **learning rate**) is the step size. If it's too big, the weights jump around and
the loss explodes. If it's too small, training takes forever.

## 2. The loss (`loss_fn`)

We use the **Huber loss** (PyTorch calls it `smooth_l1_loss`) on the normalized outputs
(doc 08, section 5). For each number, with error `e = prediction - label`:

```
huber(e) = 0.5 · e²          if |e| < 1
         = |e| - 0.5         otherwise
```

- For **small errors it is quadratic**, like mean-squared error: smooth, with gradients that
  shrink as you approach the answer, so training settles nicely.
- For **large errors it is linear**, like absolute error: a few strange frames (say, mid-swerve
  with the car nearly off the road) can't dominate training the way a squared error would let them.

Total loss = mean Huber over the 16 waypoint numbers + 0.5 × Huber on the speed. The 0.5
reflects that the path matters more than the exact speed.

## 3. Backpropagation: how the gradients are computed

The network is a chain of functions, `loss = L(f₅(f₄(f₃(f₂(f₁(x))))))`. The **chain rule** says
the derivative of a chain is the product of the derivatives of its links:

```
∂loss/∂w₁ = ∂loss/∂f₅ · ∂f₅/∂f₄ · … · ∂f₂/∂f₁ · ∂f₁/∂w₁
```

**Backpropagation** computes this efficiently. It starts at the loss and goes backwards
through the layers, reusing each layer's result for all the layers before it. So getting
the gradient for all 990,000 weights costs only about twice as much as one forward pass.

PyTorch's **autograd** does this for you. During the forward pass it records every operation,
and `loss.backward()` replays them in reverse, applying each one's derivative. That is the
one piece of "magic" we take from PyTorch. Everything else (architecture, loss, data,
schedule, evaluation) is written here.

**Tiny worked example.** One weight, `y = w·x`, loss `(y - t)²`. With `x = 2`, `t = 6`, `w = 1`:
`y = 2`, loss = 16, and `∂loss/∂w = 2(y - t) · x = 2 · (-4) · 2 = -16`. The gradient is
negative, so increasing `w` lowers the loss. With `lr = 0.1`, `w ← 1 + 1.6 = 2.6`, giving
`y = 5.2` and loss 0.64. Much better after one step.

## 4. Mini-batches

Computing the exact gradient over all 45,000 training frames for every step would be very
slow. Instead, each step uses a random **mini-batch** of 128 frames. The batch gradient is a
noisy estimate of the true one, and that's fine: many quick, slightly noisy steps beat a few
slow perfect ones. The noise even helps avoid bad spots. This is **stochastic gradient
descent (SGD)**.

One **epoch** = one pass over all the training frames, in a new random order each time
(`rng.permutation`). 51,000 / 128 ≈ 400 steps per epoch (v2 dataset, 85% for training).

## 5. AdamW: a smarter step

Plain SGD uses the same step size for every weight. **Adam** (Kingma & Ba, 2015) adapts the
step size per weight. For each weight it keeps two running averages of its gradient `g`:

```
m ← 0.9   · m + 0.1   · g          momentum: the average direction (smooths out batch noise)
v ← 0.999 · v + 0.001 · g²         average squared size of recent gradients
m̂ = m / (1 - 0.9ᵗ),  v̂ = v / (1 - 0.999ᵗ)       bias correction (m, v start at 0)
w ← w - lr · m̂ / (√v̂ + 1e-8)
```

Dividing by `√v̂` makes the step size roughly `lr` for every weight, whether its gradients
are huge or tiny. That's why Adam works well without much tuning.

**AdamW** (Loshchilov & Hutter, 2019) adds **weight decay**: each step it also shrinks every
weight slightly, `w ← w - lr · 1e-4 · w`. It is done separately from the gradient step (that's
the "W", for decoupled). This gently prefers small weights, which tends to give smoother
functions that generalize better.

## 6. Learning-rate schedule (`lr_at`)

```
lr
1e-3 |    ____
     |   /    ‾‾‾‾---___
     |  /               ‾‾--__
     | /                      ‾-_
   0 |/__________________________‾-___ step
      warm-up      cosine decay
      (300 steps)
```

- **Warm-up:** at the start, Adam's averages are not settled and BatchNorm statistics are
  random, so big steps can throw the weights somewhere bad. Ramping the rate up linearly
  over 300 steps avoids that.
- **Cosine decay:** large steps early on to make fast progress, then smaller and smaller
  steps to settle into a good minimum. `lr = peak · ½(1 + cos(π · progress))`.

## 7. Validation: measuring honestly (`split_episodes`, `evaluate`)

The network could simply **memorize** training images. To tell real learning from
memorization, 15% of the episodes (the last 90 of 600, which is 30 of each map because maps
take turns) are **held out**. (The first run held out 10%, the last 12 of 125 episodes.
`round(12.5)` is 12 because Python rounds halves to even. Twelve roads made the validation
numbers jumpy, so v2 uses more.) The held-out data is never used for
training, only for measuring.

**Split by episode, not by frame.** Consecutive frames are nearly identical. If frame 100
were in training and frame 101 in validation, a network that memorized frame 100 would score
well on frame 101. Holding out entire episodes means the validation roads and looks have
never been seen. `test_validation_split_is_by_episode` checks this.

Metrics, in real units:
- **ADE** (average displacement error): the mean distance in metres between predicted and
  true waypoints, averaged over all 8.
- **FDE** (final displacement error): the same, but for the farthest waypoint (16.8 m ahead).
  It's usually the largest error, because the far road is small in the image.
- **speed_mae**: mean absolute target-speed error in m/s.

The checkpoint with the lowest validation ADE is saved as `best.pt`.

**Early stopping** (`patience = 4`): if the validation ADE hasn't improved for 4 epochs in a
row, training stops by itself. In the first run we stopped by hand when the curve turned
upward (doc 10). Now the trainer does it, so you don't waste half an hour of CPU making the
network worse.

**Overfitting** looks like this in `log.csv`: training loss keeps falling, but validation
loss stops falling and starts rising. The network has started memorizing. Dropout, weight
decay, augmentation and more data all fight it.

## 8. Data augmentation (`make_batch`)

Each time a frame is used, it gets a random variation, so the network never sees exactly
the same input twice:
1. **Camera grain:** Gaussian noise at the episode's `pixel_noise` level (doc 07, section 3).
2. **Exposure:** multiply by a random gain in 0.85–1.15 and add a random offset in ±12,
   like a camera's auto-exposure changing.

3. **Colour cast:** each of R, G, B gets its own gain in 0.92–1.08 (the same for all three
   stacked frames, so motion between frames isn't disturbed), like a different camera's white balance.

We **don't** flip images left-to-right, which is a common trick elsewhere. A flipped image
shows a car driving on the *left* side of the road, which would teach the wrong rule.

## 9. Feeding the data (`cache.py`)

The dataset is 125 compressed files. Decompressing them every epoch is slow, and the
uncompressed cropped frames (about 1.9 GB) might not fit in free RAM. So the first training
run builds a **cache** once:
- `frames.u8`: every cropped frame back to back as raw bytes, written episode by episode so
  only one episode is ever in memory.
- `index.npz`: labels, speed, noise level, episode id, and the 3 frame numbers to stack for
  every frame (precomputed with `stack_indices`, so history never crosses into another episode).

The trainer opens `frames.u8` with **`np.memmap`**. The operating system treats the file as
if it were an array in RAM, but only loads the pages that are read, and keeps recently used
pages cached. On a machine with plenty of free RAM it ends up fully cached. With little free
RAM it still works, just with more disk reads.

`make_batch` sorts the batch's frame numbers (sequential reads are faster) and reads each
needed frame once, even when two samples share frames.

## 10. Sanity checks before trusting a run

- **Can it overfit one batch?** (`test_model_can_overfit_one_batch`) A healthy network+loss
  can memorize 8 examples. If the loss won't drop, something is wired wrong.
- **Does the cache match the raw data?** (`test_cache_matches_raw_episodes`)
- **Are batches assembled correctly?** (`test_batches_have_the_right_frames`)
- **Watch `log.csv`.** The loss should fall quickly in epoch 1, then slowly.

## 11. Results

See doc 10, section 5, for the numbers from the first training run and the driving exam.
