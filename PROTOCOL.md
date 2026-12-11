# Frozen main protocol • 8 December 2026

Frozen before the first main run or held-out evaluation. Machine-readable configuration is configs/main.json. The reference implementation is the M4 commit.

## Question and estimand

Estimate greedy point-win fraction at 60,000 environment ticks against the fixed right-hand tracker. The experimental unit is an independently initialized training run. Compare delayed-target vanilla DQN with three one-factor interventions. Each seed is used once per condition. Matches and timeouts are secondary outcomes.

## Design

- Five seed blocks 101–105. The paired conditions share initialization and initial random stream construction. Their trajectories can diverge after different actions.
- Uniform replay capacity 20,000, batch 64 without replacement. First update at tick 512, then every fourth tick. Adam learning rate 0.001, betas (0.9, 0.999), epsilon 1e-8, no weight decay. Discount 0.99, mean Huber loss, no gradient clipping. Copy target after the update every 250 ticks.
- Exploration falls linearly from 1 to 0.05 in 16,000 ticks then stays fixed. Online-target condition uses a detached copy of the current predictions in each target computation. Recent-batch condition takes the last 64 consecutive transitions at the same update rate. Fixed-exploration condition uses epsilon 0.20 throughout, changing both timing and total exploration.
- Evaluate at initialization and each 5,000 ticks on the same 30 development serves, 2000–2029. Only final weights enter held-out evaluation. Demo uses vanilla seed 101, regardless of score.
- Primary held-out schedule 90000–90099, identical for all models, random and reactive controls. Opponent, physics and cap as in env.py. Random baseline uses an independent per-serve action generator. Every timeout stays in the denominator.
- Record wins, losses, caps, average return, interactions, runtime and ten-point match results with draws. Report all seed scores, mean and sample SD, and paired differences versus vanilla. Secondary stability descriptor is mean absolute successive change in development win fraction from 20,000 to 60,000 ticks. It measures checkpoint-to-checkpoint change on this finite panel.
- No exclusions for poor performance, no interim stopping and no hyperparameter retuning. Retain failures, verify recovery file hashes and resume the same configuration. If a failure cannot be recovered, report the missing cell. Descriptive uncertainty only. Five training seeds and one common serve panel do not support precise population inference.
- Pilot seeds 31–33 required 9.2–10.2 seconds each for 30,000 ticks. Their final development win counts were 18, 19 and 19 of 30, with 7, 10 and 11 caps. Earlier scores fluctuated. Doubling the pilot horizon supplies eight post-decay intervals from 20,000 ticks and allows all three ablations with five seeds on a single CPU stream.

## Execution

Run `python scripts/study.py configs/main.json` from the repository root in the project environment. Run IDs and statuses are recorded in results/runs/main-ledger.json. Use a fresh --root for an independent reproduction. Preserve the frozen matrix, raw run directories and any deviations.
