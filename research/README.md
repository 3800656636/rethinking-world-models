# World model code

Run all commands from the repository root with Python 3.11 or later, PyTorch and NumPy. The public modules consolidate the experiment code, keeping parameter names and shapes. They use portable readers for aligned windows and cached embeddings. The original GPU cache and server orchestration are separate from these modules.

~~~sh
python -m pip install -r requirements.txt
python -m research.smoke
python data/verify.py
~~~

The smoke test runs the model for all four environments, checks action causality and planning scores, backpropagates through all six training objectives and runs both training loops on small synthetic tensors. The independent model has 1,800,784 parameters for Push-T, 1,802,772 for Two-Room and Reacher, and 1,805,802 for Cube. The shared-representation predictor has 10,791,360 trainable parameters.

## Independent training

~~~sh
python -m research.train two-room windows run-full --variant A0 --epochs 1
python -m research.train two-room windows run-pred --variant C5 --epochs 1
~~~

Choose push-t, two-room, reacher or cube. Each output path must be new. Use --bf16 on compatible hardware. The default order follows the anchor file. Use --shuffle to permute windows. The mean prediction loss covers five future world states. See Appendix L and [the table export](../data/tables/L1.csv) for C1 through C5. All settings use the same network.

| ID | Auxiliary losses in addition to prediction |
| --- | --- |
| A0 | Mask, hinge, imitation |
| C1 | Hinge, imitation |
| C2 | Mask, imitation |
| C3 | Mask, hinge |
| C4 | Mask |
| C5 | None |

The windows directory holds uncompressed numeric NumPy arrays. Start from the original offline RGB and action data, using the split and window rules in Appendices H and I. The [evaluation archive](../data/README.md) provides control results separately.

| File | Shape | Definition |
| --- | --- | --- |
| frames.npy | T × 224 × 224 × 3 | uint8 RGB observations in temporal order |
| actions.npy | T × d | Raw continuous actions. Row t moves frame t toward frame t+1. Pad terminal rows to match frames. |
| anchors.npy | N × 2 | Integers. Each row holds an absolute frame index t and a valid-long-history flag 0 or 1. |
| background.npy | 224 × 224 × 3 | Training-set background image in the same pixel scale |
| mean.npy, std.npy | d each | Training action statistics, with positive standard deviations |

The physical stride s is 3 for Push-T and 5 otherwise. d is 5 for Cube and 2 otherwise. An anchor requires observed frames t−3s through t and targets through t+5s sampled at stride s. It also requires t−8s through t−4s if the flag is set. Construct anchors within trajectories and the training split. Only the first half of each batch uses the optional prefix. Actions are read at every physical step. The trainer stores online, target and core state dictionaries in each epoch file.

## Frozen LeWM representations

~~~sh
python -m research.train shared embeddings run-ft --predictor initial.pt --head head.pt --epochs 5
~~~

Supply z.npy of shape [N,7,192] after frozen visual encoding and projection and u.npy of shape [N,6,192] after frozen action encoding. Each embedding in u covers five ordered Push-T actions. Use aligned, unshuffled transitions inside each window. initial.pt is the state dictionary of the separately pretrained matching Predictor. head.pt holds the official prediction head state dictionary, with or without the net. prefix. The head uses a linear layer, BatchNorm, GELU and a linear output. Only the predictor receives optimizer updates. The next-state loss uses all six transitions with teacher forcing. See Section 4.5 and Appendix H for initialization and training details.

## Prediction and planning

[model.py](model.py) implements the encoders, Writer, Generator, compressor, gates and comparator supervision. [shared.py](shared.py) implements the matched predictor. [planning.py](planning.py) includes memory updates from observations, candidate scoring, RMS recalibration and the bounded Push-T CEM solver. Pass grouped standardized actions to observe and cost. Pass the raw training mean and standard deviation to cem. The solver returns a sequence in the environment action range. Use the recorded environment conventions for action execution and success testing.

## Scope

This release includes the model implementations, training objectives, portable training loops, planning primitives and result verification. Original training datasets, simulator installations, pretrained checkpoints and the full benchmark runners are external. The provided CPU tests verify numerical operations and file interfaces. Closed-loop scores are from the archived experiments described in the paper.
