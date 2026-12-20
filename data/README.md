# Evaluation data

Rethinking World Models: Turning Intermediate Results into Premises · Anonymous

## Map to the paper

- Table 1a and Table 1b correspond to Original and Generalization in cases.csv and results.csv. The records cover 700 tasks, 58 available model–environment–split combinations and 5,150 outcomes on the RTX 4090 D. Reacher uses EGL. Each environment has 100 generalization tasks. The original sets have 100 Push-T, 100 Two-Room, 50 Reacher and 50 Cube tasks.
- index.csv lists the number, path, caption and row count for every table. The tables directory contains 43 CSV files for 42 numbered tables, with the two panels of Table 1 separated. Cells retain displayed precision. Table 1 numbers are percentages. An em dash marks an unavailable result.
- Table 2 and Appendix E use the separate experiment with frozen LeWM representations. Table 3 and Appendix A use RTX 5090 ablations. Table 4 and Appendix D report interventions and diagnostics. Appendix J separates device-specific comparisons. See Tables J4 and J5 before comparing across runs. These tables are aggregate exports.
- Appendix K uses Cube generalization cases 75, 9 and 86 from Table 1b. For the quantitative trajectories see cube/positions.csv. Video frames are provided for those cases plus 5 and 8.

## Appendix L

loss_cases.csv contains 1,800 records for Two-Room. IDs A0 and C1–C5 denote the full objective and the five loss variants. C4 reuses the run without comparator supervision. Epoch 0 denotes the official LeWM checkpoint. These rows include overlapping baselines from Table 1. Keep these comparisons separate from the 5,150 outcomes below. Use the first 25 steps for New R1 and all 50 for New final.

## Case-level records

Join by (task, split, case_id) to compare models. IDs start at 1 within each task and split. Each model has at most one row per key. first_hit_step is counted from 1 in physical steps. Zero means the criterion was never reached. success equals 1 if a hit occurred at least once. The final state can be outside the target again. Scores use first hits within 30 physical steps for Push-T and 50 for the other environments. See Appendix I for task definitions.

The SM E1 and SM E2 rows are the independent state machine after one and two training epochs. LeWM uses its official checkpoint with observation history. GCBC on Two-Room uses proprioception. Missing combinations have no rows. Compute the four-task mean by averaging the four environment percentages equally, only for complete models.

## Cube rollouts

All rows in cube/positions.csv correspond to Cube / Generalization. Each of the 100 cases has 51 physical time points for SM E1, SM E2 and LeWM, including the initial state at step 0. The block and target coordinates and their Euclidean distance are in meters. Success is the first step from 1 through 50 at which distance is at most 0.04 m. Coordinates come from the simulator and serve only for evaluation. The table contains 15,300 rows.

For the frame gallery we group cases by whether E1 and LeWM succeed, sort by initial block-to-goal distance and take index floor(n/2) starting at zero within each group. This yields 75 (E1 only), 9 (both), 86 (LeWM only) and 5 (neither). Case 8 adds the first remaining task by ID where E1 first hits in the second planning round. The gallery illustrates different outcomes. Use the full 100 cases for scores.

In cube/<case_id>/ the same start.png and goal.png serve all three models. Frame e1_1.png is the state after the first action, and e1_50.png after the last. The other prefixes are e2 and lewm. We rendered archived simulator states locally at 224 × 224 with MuJoCo, using the recorded goal observation. The frames show executed trajectories. The archived evaluations supply all scores. No new planning run was performed.

Each trace.json contains initial (21 qpos, then 20 qvel), goal (target xyz in meters), and three objects named e1, e2 and lewm. Each contains first (0 for no hit), distances (51 values in meters), actions (50 × 5 commands), and states (50 × 41 post-action states). The block xyz is at zero-based indices 14 through 16. Each action at array index i leads to state i and distance i+1.

## Verification

Run Python 3.9 or newer on verify.py in this directory. It uses only the standard library. It checks hashes, table indexing, task keys, scores, first hits, 3D distances, selected states and frame counts. The archive contains evaluation records, table exports and selected rollouts. Training videos and checkpoints are separate research assets.
