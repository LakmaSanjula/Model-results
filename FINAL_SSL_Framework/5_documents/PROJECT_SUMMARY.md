# Project summary

**Thesis:** An Uncertainty-Aware Human-in-the-Loop Framework for Reliable Recognition in Low-Resource Sign Languages (MCS320).
**Case study:** Sinhala Sign Language, SSL400 dataset. 83 known signs (2,484 clips) and 299 other signs (1,683 clips) used as unknown signs.

## 1. Steps

| # | Step | Result |
|---|---|---|
| 1 | Proposal | Accepted after revision |
| 2 | First study: ST-GCN, body pose only, 121 signs | 68.5 % accuracy (3 seeds). Different signs and test clips, so not comparable with the rows below |
| 3 | Data cleaning; body + hand landmarks from 4,236 videos | 83 signs with enough clips |
| 4 | Base BiGRU recogniser and webcam app | 91.5 % (5-fold), real time on a CPU |
| 5 | BiGRU vs ST-GCN on the same folds | 91.8 % vs 89.0 %: BiGRU chosen |
| 6 | Four uncertainty methods compared (BiGRU) | Temperature scaling best calibrated: ECE 0.106 to 0.014 |
| 7 | Accept / verify / unknown policy and feedback log in the app | A threshold alone barely stops unknown signs |
| 8 | Camera-angle augmentation | BiGRU at 30 degrees yaw: 27 % to 85 %; normal clips: 91.8 % to 89.5 % |
| 9 | BiGRU-OE: cosine output layer + training on 99 unknown signs | 90.3 % accuracy (vs 89.5 %, p = 0.17, not significant). ECE before temperature scaling 0.099 to 0.047; after scaling the BiGRU is better (0.014 vs 0.039) |
| 10 | ST-GCN veto and conformal word lists | See section 2 |
| 11 | HITL simulation, 5 conditions, 3 seeds, 4 rounds | See section 2 |
| 12 | Policy corrected (`knn` to `energy`) | Unknown signs wrongly accepted: 21.2 % to 13.9 % |

## 2. Novel contributions

The novelty is the integration and evaluation of these parts for a low-resource sign language, not a new learning algorithm.

### Novelty 1: rejecting unknown signs (strong)

Signs with too few clips to learn are normally discarded. Here they teach and test "I don't know".

| System (5-fold) | Unknown signs wrongly accepted | Known signs auto-accepted | Error among accepted, 20 % unknown |
|---|---|---|---|
| BiGRU (baseline) | 41.6 % | 87.5 % | 14.4 % |
| BiGRU-OE | 25.7 % | 88.4 % | 10.8 % |
| BiGRU-OE + unknown check | 25.6 % | 88.4 % | 10.8 % |
| BiGRU-OE + ST-GCN veto | 23.8 % | 81.7 % | 9.0 % |
| **BiGRU-OE + check + veto (proposed)** | **13.9 %** | 79.9 % | **6.4 %** |

The check and the veto help little alone; together they nearly halve the wrong accepts of BiGRU-OE. The cost is more questions to the user.

### Novelty 2: learning from users without losing unknown-sign rejection (strong)

Mean of 3 seeds after 4 rounds. Simulated user; policy without the veto, `knn` score.

| Condition | Accuracy | Unknown signs accepted |
|---|---|---|
| A: plain BiGRU, retrained | 85.4 % | 21.9 % |
| B: BiGRU-OE, no retraining | 85.9 % | 11.5 % |
| C: retrained without unknown signs | 89.6 % | 20.1 % |
| **D: retrained with unknown signs (proposed)** | 89.0 % | **14.6 %** |
| E: as D, random questions | 87.6 % | 11.9 % |

True in all 3 seeds: D accepts fewer unknown signs than C, and D is more accurate than B and E.
Not supported: D is not more accurate than C, and B and E accept fewer unknown signs than D.

### Novelty 3: short word lists with conformal prediction (medium)

The app shows 2.7 words on average instead of a fixed 5. The full sets contain the right sign for 98.4 % of clips. The list shown is capped
at 5 words and contains it for 96.9 % (fixed top 5: 97.1 %). When the user is actually asked: 86.2 % (fixed top 5: 87.2 %).
The benefit is a shorter list, not higher accuracy.

### The framework as a whole, and the evidence for Sinhala Sign Language

Accept / verify / unknown routing, user answers and safe retraining in one working system, with calibration, risk and robustness
results for Sinhala Sign Language. No earlier calibration study for it was found.

## 3. What not to claim

- **That the methods are new.** Outlier exposure, energy scores, conformal prediction and temperature scaling already exist.
- **"First conformal prediction for gestures."** Used for aircraft hand signals (arXiv 2312.05195) and video actions (arXiv 2502.06631).
- **"First to show that continual learning harms unknown detection."** See OpenCIL (arXiv 2407.06045), arXiv 2512.19725 and MORE (arXiv 2208.09734).
- **"First unknown-sign detection in sign language."** See the 2025 Politecnico di Milano thesis by Biolghini (Italian Sign Language).
- **That it works for other languages or for real users.** Neither has been tested.

The literature check was a quick web search. Do a full review before writing "to the best of our knowledge".

## 4. Limitations

- SSL400 has no signer IDs, so the same person can be in training and test clips. Accuracy on new signers may be lower.
- One training seed and one split of the unknown signs for the 5-fold results.
- The `energy` correction was made after the first test results had been seen. The rule itself uses only the separate `stream` signs, but a new
  split of the unknown signs would confirm the result.
- The 5 % error target holds for known signs (2.3 %) but not when 20 % of signs are unknown (6.4 %).
- The HITL user is simulated and always answers correctly.
- The app was checked with saved landmarks. The final model has not been tested with a live camera.

## 5. Proposal feedback and where it stands

| Reviewer comment (first review) | Status |
|---|---|
| State the measurable failure of existing systems | Can be answered: the baseline accepts 41.6 % of unknown signs as a wrong word |
| Separate accuracy from reliability | Done: accuracy, ECE, risk-coverage and unknown-sign results are reported separately |
| Scope is broad | Focus on novelty 1 and 2; keep the sentence / LLM part small |
| Signer-independent split | **Not possible with SSL400** (no signer IDs). Needs new recordings |
| Number of users | **Open.** One simulated user so far |
| Continual-learning episodes and retraining frequency | Done: 4 rounds, retraining after every 159 signs |
| Replay-buffer size and class balancing | Full replay (1,241 clips + all verified clips), no class balancing. This differs from the proposal, so explain it |
| Controlled real-world conditions | Partly: camera angle, distance, speed, noise and missed hands, simulated on landmarks. **Lighting and backgrounds are open** |
| Compare with previous research | **Open** |

## 6. Still to do

1. Test the app with a live camera.
2. Test with new signers, in different lighting and backgrounds, with a usability survey (SUS). Ask about ethics approval early.
3. Compare results with published Sinhala Sign Language work, as the reviewer asked.
4. Repeat novelty 1 with more seeds and other unknown-sign splits, needed most for a paper.
5. Small Sinhala sentence + LLM demo, as promised in the proposal.

## 7. Credit

The base recogniser and webcam app come from https://github.com/inushaPeiris/gesture-recognition-module-ssl400. Cite it, and separate it from the
additions made here: the policy, unknown-sign training, veto, conformal word lists, feedback log and HITL evaluation.
