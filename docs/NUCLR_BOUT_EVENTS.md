# NuCLR with lick-bout inputs

This optional input extension adds two binary time series to each sampled spike
window: lick-bout onset and lick-bout offset. Each uses the same bins as the spikes.
A learned projection of the two channels is added to each neuron's temporal
tokens before temporal and population attention. The contrastive loss, paired
window sampling, neuron dropout, and embedding dimensions are unchanged.

Bouts combine both lick spouts. A gap greater than `data.bout_gap_s` (default
0.5 seconds) separates bouts; the final contact marks offset. Boundaries are
detected on the full observed behavior intervals before cropping windows. Windows
are restricted to observed behavior with a gap-sized margin at both ends, further
intersected with the requested data selection. This prevents recording boundaries
or gaps from becoming false bout events. Missing lick streams exclude a recording
with a reason in the data manifest; an explicitly available empty stream is valid.
There is no response smoothing, trial averaging, outcome input, or additional loss.
Offset detection uses subsequent silence and is intended for retrospective encoding.

The opt-in preset is `src/configs/nuclr_bout_events.yaml`. It inherits the existing
3.5-second, 20-ms-bin, 128-dimensional setup, selects observed behavior, and writes
to a separate output root. Existing presets stay spike-only.

When authorized to start a new run:

```bash
venv/bin/python scripts/train_nuclr_bout_events.py
```

To initialize a new event-informed run from plain pretrained NuCLR weights:

```bash
venv/bin/python scripts/train_nuclr_bout_events.py stage=finetune checkpoint=/path/to/checkpoint.pt
```

Match `sampling.duration`, `sampling.bin_size`, `model.bins_per_latent`, `model.dim`,
and `model.heads` to that checkpoint; the preset assumes the 3.5-second setup.
The new event projection starts at zero while all existing weights load strictly.
Adaptation creates a new run and optimizer. `resume` continues the saved model's
configuration and does not add event inputs to a spike-only run.

Standard embedding export supplies the same event channels automatically when
using the saved data configuration. Explicit target data must specify the same
`bout_gap_s`. Direct model calls require `bout_events` shaped `[2,T]` for an
unbatched spike window or `[B,2,T]` for a batch, in onset/offset order, on the same
device. Packed calls take one event window per packed recording. Event-enabled
models reject missing channels rather than silently exporting spike-only embeddings.
