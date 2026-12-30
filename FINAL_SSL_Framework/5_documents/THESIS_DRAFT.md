# An Uncertainty-Aware Human-in-the-Loop Framework for Reliable Recognition in Low-Resource Sign Languages

**Case study: Sinhala Sign Language**

| | |
|---|---|
| Course | MCS320, Individual Project, Master of Computer Science, UCSC |
| Author | L. S. Gamage (index 23440236) |
| Supervisor | Dr. Dharshana Kasthurirathna |
| Status | **First full draft, 29 December 2026** |

> Parts that still need work are marked **[TO DO]**. Search for that word to find them all. The last section, *Notes for the author*, lists the main ones. Delete this box and that section before submission.

## Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
- [2. Background and related work](#2-background-and-related-work)
- [3. Dataset and preprocessing](#3-dataset-and-preprocessing)
- [4. The proposed framework](#4-the-proposed-framework)
- [5. Live application](#5-live-application)
- [6. Experiment design](#6-experiment-design)
- [7. Evaluation and results](#7-evaluation-and-results)
- [8. New findings](#8-new-findings)
- [9. Novelty of the research](#9-novelty-of-the-research)
- [10. Discussion](#10-discussion)
- [11. Limitations](#11-limitations)
- [12. Conclusion and future work](#12-conclusion-and-future-work)
- [References](#references)
- [Appendix A. Settings](#appendix-a-settings)
- [Appendix B. Files and how to repeat the work](#appendix-b-files-and-how-to-repeat-the-work)
- [Notes for the author](#notes-for-the-author)

---

## Abstract

Most Sinhala Sign Language recognition systems are judged by accuracy alone. They return one word for every sign, even when the model is unsure or was never taught that sign. In this work a normal recogniser with 89.5% accuracy accepted 41.6% of unknown signs as a wrong word.

This thesis presents a framework that decides, for each sign, whether to accept the word, ask the user, or say that the sign is unknown. It then learns from the user's answers. The case study uses the public SSL400 dataset: 83 signs (2,484 clips) are recognised, and 299 signs with too few clips to learn (1,683 clips) are used to teach and test rejection.

The recogniser is a bidirectional GRU on body and hand landmarks with a cosine output layer, trained with outlier exposure. It reaches 90.3% accuracy in 5-fold cross-validation. An energy-based unknown check and a second model (ST-GCN) that must agree before a word is accepted reduce wrongly accepted unknown signs from 41.6% to 13.9%. When 20% of signs are unknown, errors among accepted words fall from 14.4% to 6.4%. The cost is that more signs are sent to the user.

In a simulated human-in-the-loop experiment with three seeds, retraining on user answers raised accuracy from 85.9% to 89.0%. Keeping the unknown signs in retraining limited the loss of rejection ability: 14.6% of unknown signs were accepted, against 20.1% without them. Among four uncertainty methods, temperature scaling gave the best calibration (expected calibration error 0.106 to 0.014). The framework runs as a webcam application on a normal CPU.

The results come from recorded clips and a simulated user. Tests with new signers and real users remain to be done.

**Keywords:** sign language recognition, Sinhala Sign Language, low-resource languages, uncertainty estimation, calibration, open-set recognition, conformal prediction, human-in-the-loop learning

---

## 1. Introduction

### 1.1 Background

More than 1.5 billion people live with some degree of hearing loss, and this may pass 2.5 billion by 2050 (WHO, n.d.). In Sri Lanka, about 300,000 Sinhala-speaking people are deaf or hard of hearing (Udugama et al., 2024). Many of them use Sinhala Sign Language (SSL), which was officially recognised in 2017 (NewsIn.Asia, 2017).

Automatic recognition could help SSL users communicate with people and computer systems that do not know the language. But SSL is a *low-resource* language: public datasets are small, most signs have only a few recordings, and there are few published tools.

### 1.2 Problem

Existing SSL work mainly reports accuracy on a fixed list of signs. This leaves three problems when a system is used in practice.

1. **The system does not know when it is wrong.** It returns a word without a trustworthy confidence.
2. **The system does not know what it does not know.** A user will make signs outside the vocabulary, and a normal classifier must still choose one of its known words.
3. **The system does not improve after release.** User corrections are not collected or used.

The second problem can be measured. A normal recogniser trained in this work has 89.5% accuracy, but it accepts **41.6% of unknown signs as a wrong word**. If one sign in five is unknown, **14.4% of the words it accepts are wrong**. High accuracy therefore does not mean that the system is reliable.

This thesis separates two ideas:

- **Accuracy:** how often the most likely word is right, for signs the model was taught.
- **Reliability:** how often the words the system *accepts without asking* are right, including when the sign is unknown, and whether its confidence matches how often it is right.

### 1.3 Research questions

1. **RQ1.** How can an uncertainty-aware deep learning framework improve the reliability of real-time Sinhala Sign Language recognition in a low-resource setting? Here, reliability is measured by calibration, by the error among accepted words, and by the share of unknown signs that are wrongly accepted.
2. **RQ2.** Which method gives the best calibrated confidence: Monte Carlo Dropout, softmax confidence, predictive entropy or temperature scaling?
3. **RQ3.** How can human-in-the-loop continual learning use user-verified samples to improve recognition while limiting forgetting and class imbalance?
4. **RQ4.** How well does the framework work under real-world conditions: new signers, lighting, camera angles, backgrounds and signing speeds?

### 1.4 Objectives

The main objective is to develop and evaluate an uncertainty-aware human-in-the-loop framework for low-resource sign language recognition, with SSL as the case study. The specific objectives are to:

1. build a real-time SSL recogniser from SSL400;
2. compare uncertainty methods and use the best one in an accept / verify / unknown policy;
3. build a human-in-the-loop learning process that improves the model from verified answers;
4. provide a small demonstration of sentence generation with a language model;
5. evaluate recognition, calibration, speed, robustness, learning from users and usability.

Objective 4 and the usability part of objective 5 are not finished. **[TO DO]**

### 1.5 Contributions

1. **Unknown-sign rejection with leftover classes.** Signs with too few clips to learn are normally discarded. Here they teach and test the model to say "I do not know". Together with an energy check and a second-model veto, this cuts wrongly accepted unknown signs from 41.6% to 13.9%.
2. **Learning from users without losing rejection ability.** The thesis measures, for sign recognition, what retraining on user answers does to unknown-sign rejection, and shows that keeping the unknown signs in retraining limits the damage in all three seeds.
3. **Shorter word lists.** Conformal prediction chooses how many words to show the user. The list has 2.7 words on average instead of 5, and contains the right word almost as often (96.9% against 97.1%).
4. **A reliability evaluation for SSL.** Calibration, risk-coverage, unknown-sign and robustness results on SSL400, with a working application.

The individual methods are known. The contribution is how they are combined, and what the evaluation shows for a low-resource sign language. Section 8 lists the findings, and Section 9 explains what is new compared with earlier work.

### 1.6 Scope

The work covers isolated signs, not continuous signing. The vocabulary is 83 signs. The framework is designed so that it does not depend on one language, but it has been tested only on SSL.

---

## 2. Background and related work

**[TO DO] This section is a base. It needs a full literature review before submission.**

### 2.1 Sinhala Sign Language recognition

| Work | Approach | Limitation |
|---|---|---|
| Punchimudiyanse and Meegama (2017) | Written Sinhala to SSL with a 3D avatar | The other direction (text to sign); about 50 signs |
| Perera and Jayalal (n.d.) | CNN with SIFT | Small vocabulary |
| Sewwantha and Ginige (2021) | Mask R-CNN with NLP | Static signs only |
| Gedaragoda et al. (2023) | MediaPipe with SVM, KNN and random forest | Static signs only |
| Haputhanthri et al. (2023) | Hand gesture and lip motion video, sentence level | 22 sentences; best word error rate 12.70% |
| Charuka et al. (2023) | ProtoSign: few-shot learning on skeletons | Word level; SSL50 dataset |
| Neethamadhu (2025) | Transfer from Indian Sign Language to a 64-word SSL dataset | Gain of up to 8% with 2–3 clips per sign, smaller with more clips |
| Abhishek and Sumanathilaka (2025) | The SSL400 dataset | A dataset, not a reliability study |

None of the SSL works reviewed so far reports calibration, rejects unknown signs, or learns from user corrections. **[TO DO: confirm this by reading each paper in full.]**

### 2.2 Recognition models

Landmark-based recognition uses body and hand points, here from MediaPipe (Lugaresi et al., 2019), instead of raw video. This makes the input small and removes most of the background.

- **Recurrent networks** such as the GRU (Cho et al., 2014) read the landmarks frame by frame.
- **Graph networks** such as ST-GCN (Yan et al., 2018) treat the joints as a graph that changes over time.

### 2.3 Uncertainty and calibration

A model is calibrated if predictions with 80% confidence are right about 80% of the time.

- **Softmax confidence** uses the highest class probability (Hendrycks and Gimpel, 2017).
- **Predictive entropy** measures how spread out the probabilities are.
- **Temperature scaling** divides the outputs by one number learned on held-out data (Guo et al., 2017).
- **Monte Carlo Dropout** averages several predictions with dropout switched on (Gal and Ghahramani, 2016).

Selective prediction uses the confidence to decide when to answer and when to refuse (Chow, 1970; Geifman and El-Yaniv, 2017).

### 2.4 Unknown-class detection

- **Outlier exposure** trains the model to be unsure on examples outside its classes (Hendrycks et al., 2019).
- **The energy score** uses all class outputs instead of only the highest one (Liu et al., 2020).
- **Nearest-neighbour scores** compare a clip with the training clips (Sun et al., 2022).

For sign language, Biolghini (2025) studied unknown-sign detection for Italian Sign Language with 46 and 72 signs.

### 2.5 Conformal prediction

Conformal prediction returns a set of classes that contains the right one with a chosen probability (Angelopoulos and Bates, 2021). Clustered conformal prediction shares thresholds between similar classes, which suits datasets with few examples per class (Ding et al., 2023). It has been tested on multi-user data (Garcia-Ceja et al., 2023) and used to support human decisions in video action recognition (Bary et al., 2025).

### 2.6 Continual and human-in-the-loop learning

A model that is retrained on new data can lose what it learned before (McCloskey and Cohen, 1989). Replaying old examples reduces this. Studies on images show that continual learning can also harm unknown-class detection (Kim et al., 2022; Miao et al., 2024; Gupta et al., 2025).

### 2.7 Research gap

1. SSL work reports accuracy, but not calibration or the error among accepted words.
2. SSL systems do not handle signs outside their vocabulary.
3. The effect of learning from users on unknown-sign rejection has not been studied for SSL.

---

## 3. Dataset and preprocessing

### 3.1 SSL400

SSL400 is the largest public SSL dataset (Abhishek and Sumanathilaka, 2025). The copy used here has these properties:

| Property | Value |
|---|---|
| Clips | 4,236 |
| Sign classes | 383 in 16 categories (the dataset paper gives 384) |
| Clips per sign | Median 7; 30 signs have only one clip |
| Signs with at least 20 clips | 80 |
| Video format | 512 × 512, 10 frames per second, about 3.2 seconds |
| Identical files | 42 groups; 23 of them appear under more than one word |
| Signer labels | None |

Two facts shape the whole project. Most signs have too few clips to learn, and there are no signer labels, so a test on new signers is not possible with this dataset.

### 3.2 Landmark extraction

The landmark files supplied with the dataset contain body points only, with no fingers. The landmarks were therefore extracted again from the videos with MediaPipe: 33 body points and 21 points per hand.

- All 4,236 videos were processed without errors.
- The body was found in 99.6% of frames.
- A hand was found in 72% of frames. Most of the other frames show hands at rest.

Adding the hands improved a simple baseline (extremely randomised trees, 78 signs) from 72.6% to 83.3%.

### 3.3 Cleaning and vocabulary

- Identical files under different words were removed, because their label is not clear.
- Identical files under the same word were reduced to one.
- One pair of words with the same recordings (Phone and Telephone) was merged.

In total 69 clips were removed. The signs were then divided as follows:

| Group | Signs | Clips | Use |
|---|---|---|---|
| **Known signs** | 83 | 2,484 (16–116 per sign, median 26) | Training and testing the recogniser |
| Unknown: training | 99 | 626 | Outlier exposure |
| Unknown: stream | 100 | 551 | Choosing the unknown score; unknown signs in the human-in-the-loop stream |
| Unknown: test | 100 | 506 | Reporting results only |

The unknown signs are divided **by sign**. A sign used for testing is never seen in training, which is what happens when a real user makes a new sign.

![Dataset overview](../2_supporting_results/recognition_5fold/figures/01_dataset_overview.png)

*Figure 3.1. Overview of the 83 known signs.*

### 3.4 Features

Each clip becomes 32 frames with 178 numbers per frame:

| Part | Numbers | Description |
|---|---|---|
| Upper body | 46 | 23 points (x, y), centred on the shoulders and divided by shoulder width |
| Hand shape | 126 | 21 points (x, y, z) per hand, relative to the wrist and divided by hand size |
| Hand position | 4 | Wrist position of each hand relative to the shoulders |
| Hand present | 2 | 1 if the hand was found, 0 if not |

If a hand is missing for up to 3 frames, the gap is filled from the frames around it. Longer gaps are set to zero.

---

## 4. The proposed framework

### 4.1 Overview

```text
 Camera ──> MediaPipe landmarks ──> 32 frames × 178 features
                                          │
                     ┌────────────────────┴───────────────────┐
                     ▼                                        ▼
           BiGRU-OE (main model)                      ST-GCN (second model)
           word, confidence, energy                          word
                     │                                        │
                     └────────────────────┬───────────────────┘
                                          ▼
                                  Decision policy
              ┌───────────────────────────┼───────────────────────────┐
              ▼                           ▼                           ▼
           UNKNOWN                     VERIFY                       ACCEPT
        energy too low         models disagree, or             everything else:
                               confidence too low              use the word
              │                           │
              └─────────────┬─────────────┘
                            ▼
              User picks from 2–5 words, names a new sign, or skips
                            ▼
              Feedback log ──> retraining with old clips + verified clips
                               + unknown signs ──> new model only if it
                               passes a check
```

*Figure 4.1. The framework.* **[TO DO: redraw as a proper diagram.]**

### 4.2 Main recogniser: BiGRU-OE

The base network is a bidirectional GRU: layer normalisation, a linear layer (178 to 128), two bidirectional GRU layers (128 units each way), average and maximum pooling over time, and an output layer. It has 0.56 million parameters.

BiGRU-OE changes two things.

**Cosine output layer.** Each sign has one learned centre. The output for a sign is 16 times the cosine similarity between the clip and that centre. A clip that is far from every centre gets low values for all signs.

**Outlier exposure.** Every training batch also contains clips of the 99 unknown training signs. For these clips the model is pushed to give every known sign the same probability. The training loss is:

```text
loss = cross-entropy on known clips + 0.5 × cross-entropy to the uniform output on unknown clips
```

### 4.3 Second model: ST-GCN

The second model is a spatial-temporal graph network with 65 points (23 body, 21 for each hand) and three inputs: position, movement and bone direction. It has 1.07 million parameters. It uses the same landmarks, but a different structure and training, so its mistakes are partly different. It is used only as a check on the main model.

### 4.4 Decision policy

For each sign the policy applies three rules in order:

1. **Unknown** if the energy score is below its threshold.
2. **Verify** if the two models name different signs (the *veto*), or if the calibrated confidence is below the accept threshold.
3. **Accept** otherwise.

The thresholds are calculated from held-out clips and are not chosen by hand:

| Setting | Rule | Value in the application |
|---|---|---|
| Temperature | Best fit on held-out known clips | 0.791 |
| Energy threshold | 95% of known signs pass the check | 3.963 |
| Accept threshold | Lowest confidence where the error among accepted known signs is below 5%, with 90% certainty (Clopper-Pearson bound) | 0.223 |

The accept threshold looks low because it applies only to signs that passed the energy check and on which both models agree.

Four unknown scores were compared: softmax, energy, distance to the nearest sign centre, and distance to the nearest training clips. The score that accepted the fewest *stream* unknown signs in the full policy was chosen. The test signs are not used by this rule.

### 4.5 Word lists with conformal prediction

When the user is asked, the application shows a short list. Every sign whose calibrated probability passes a conformal threshold is included. The target is 98% coverage. The threshold is shared between groups of similar signs (clustered conformal prediction), because most signs have too few clips for their own threshold. At least 2 and at most 5 words are shown.

### 4.6 Human-in-the-loop learning

1. The user answers only the signs that the policy sends to them.
2. Only answers given by the user are stored for training. Accepted signs are never used, because they may be wrong.
3. Retraining uses all old training clips, all verified clips, and the unknown signs, including signs that the user marked as unknown.
4. The new model replaces the old one only if its accuracy on a held-out calibration set does not fall by more than 1 percentage point.
5. The policy thresholds are then calculated again.

---

## 5. Live application

The framework runs as a webcam application on a Windows computer without a GPU.

**Same input as training.** Camera frames are resized to 512 × 512, sampled at 10 frames per second and processed with the same MediaPipe settings as the dataset.

**Finding a sign.** Recording starts when a hand is raised and stops when the hands are lowered for about 0.4 seconds. A manual mode is also available.

**Asking the user:**

| Key | Action | Used for training? |
|---|---|---|
| 1–5 | Choose a word from the list | Yes |
| 6 | Type the name of a new sign | Yes |
| 0 | Skip | No |
| No answer for 20 seconds | Skipped | No |

**Privacy.** The application stores landmarks, not video.

**Speed.** On one CPU thread the main model needs about 5 ms and the second model about 26 ms per sign. MediaPipe needs additional time for every frame. **[TO DO: measure the full delay on the target computer.]**

**Current state.** The application was checked with stored landmark clips and gives the expected decisions. The final model has not yet been tested with a live camera. **[TO DO]** Answers are saved, but retraining from saved answers has only been done in the simulation of Section 6.5. The sentence generation and language model demonstration is not built. **[TO DO]**

The recogniser and webcam application started from an existing open project (github.com/inushaPeiris/gesture-recognition-module-ssl400). The policy, unknown-sign training, veto, conformal lists, feedback log and human-in-the-loop evaluation were added in this work. **[TO DO: confirm this description and cite the project as the university requires.]**

---

## 6. Experiment design

### 6.1 Order of the work

| Step | Work | Result |
|---|---|---|
| 1 | First study: ST-GCN on body points only, 121 signs | 68.5% (3 seeds) |
| 2 | Hand landmarks extracted, data cleaned, 83 signs chosen | 2,484 clips |
| 3 | BiGRU and ST-GCN compared on the same folds | BiGRU chosen |
| 4 | Four uncertainty methods compared | Temperature scaling chosen |
| 5 | Camera-angle training added | Large gain on turned cameras |
| 6 | BiGRU-OE trained, veto and conformal lists added | Main results |
| 7 | Human-in-the-loop simulation, 5 conditions, 3 seeds | Main results |
| 8 | Unknown score corrected from nearest-neighbour to energy | Section 11 |

The first study used other signs and other test clips, so its accuracy cannot be compared with the later results.

### 6.2 Recognition

All models use the same 5 folds and the same training settings (Appendix A). Every clip is tested once by a model that did not see it in training. Results are calculated over all 2,484 clips. Confidence intervals use 1,000 bootstrap samples, and models are compared with McNemar's exact test on the same clips.

### 6.3 Measures

| Measure | Meaning | Better |
|---|---|---|
| Top-1 / top-5 | The right word is first / among the first five | Higher |
| Macro F1 | F1 score averaged over signs | Higher |
| ECE | Average gap between confidence and actual accuracy | Lower |
| Brier score | Squared error of the probabilities | Lower |
| AURC | Average error over all accept levels | Lower |
| Coverage | Share of known signs accepted without asking | Higher |
| Unknown accepted | Share of unknown signs accepted as a wrong word | Lower |
| Error at 20% unknown | Share of accepted words that are wrong if one sign in five is unknown | Lower |

### 6.4 Policy evaluation

The policy is tested by cross-fitting. For each fold, the temperature and thresholds are calculated from the other folds only. The parts are added one at a time, to show what each contributes.

### 6.5 Human-in-the-loop simulation

The known clips of each sign are divided into training (1,241), calibration (367), stream (509) and test (367). The stream also contains 127 clips of unknown signs. It is processed in 4 rounds of 159 signs. After each round the model is retrained for 15 epochs. The user is simulated and always answers correctly. The experiment is repeated with 3 seeds.

| Condition | Model | Retraining | Unknown signs in retraining | Which signs are asked |
|---|---|---|---|---|
| A | BiGRU | Yes | No | Chosen by the policy |
| B | BiGRU-OE | No | – | Chosen by the policy |
| C | BiGRU-OE | Yes | No | Chosen by the policy |
| **D (proposed)** | BiGRU-OE | Yes | **Yes** | Chosen by the policy |
| E | BiGRU-OE | Yes | Yes | Same number, chosen at random |

B shows the effect of not learning, C the effect of forgetting the unknown signs, and E the value of asking about uncertain signs. To keep the experiment small, the simulation does not use the second model.

### 6.6 Robustness

The held-out clips are changed to imitate real conditions: camera angle, camera distance, tilt, signing speed, noise, missed hands and dropped frames. The changes are applied to landmarks, not to video.

---

## 7. Evaluation and results

### 7.1 Choosing the main model

In the first comparison, without camera-angle training, the BiGRU was better than the ST-GCN: 91.8% against 89.0% (p < 0.001). It was better in all 5 folds, about half the size and about five times faster. It was chosen as the main model.

### 7.2 Recognition

| Model | Top-1 (95% interval) | Top-5 | Macro F1 | ECE | AURC | Brier |
|---|---|---|---|---|---|---|
| BiGRU | 89.5% (88.2–90.5) | 97.7% | 0.891 | 0.099 | 0.0166 | 0.168 |
| **BiGRU-OE** | **90.3% (89.1–91.4)** | 97.1% | **0.898** | **0.047** | **0.0140** | **0.155** |
| ST-GCN | 84.1% (82.6–85.6) | 96.9% | 0.838 | 0.179 | 0.0371 | 0.279 |

*Table 7.1. Recognition of 83 signs, 5-fold cross-validation, with camera-angle training. ECE is before temperature scaling.*

BiGRU-OE is not significantly more accurate than the BiGRU (p = 0.17), so training with unknown signs did not reduce accuracy. Its advantage is the rejection of unknown signs (Section 7.4). Its confidence is also better calibrated before temperature scaling, but not after it (Section 7.3). Both are clearly better than the ST-GCN (p < 0.001).

77 of the 83 signs reach at least 80%. The weakest are Cut (69%), I (69%), Ring (70%) and Time (72%). The most common confusions are between similar signs: I with Good, Hour with Time, and Help with Write.

![Accuracy per sign](../2_supporting_results/recognition_5fold/figures/11_per_sign_sorted.png)

*Figure 7.1. Accuracy per sign for the three models, sorted by the BiGRU.*

### 7.3 Uncertainty methods (RQ2)

| Method (BiGRU) | ECE | Brier | AURC | Coverage at 5% error |
|---|---|---|---|---|
| Softmax confidence | 0.106 | 0.139 | 0.0118 | 94.0% |
| Predictive entropy | 0.106 | 0.139 | 0.0125 | 93.8% |
| **Temperature scaling** | **0.014** | **0.123** | **0.0114** | **94.0%** |
| MC Dropout (20 passes) | 0.181 | 0.167 | 0.0132 | 93.4% |

*Table 7.2. Uncertainty methods, first comparison. Entropy uses the same probabilities as softmax, so its ECE and Brier score are the same.*

Temperature scaling is the best calibrated and needs almost no extra time. MC Dropout is the worst calibrated and needs 20 passes. The ranking methods are close to each other. The main difference is whether the confidence number can be trusted.

The final models show the same pattern: temperature scaling reduces ECE from 0.099 to 0.014 (BiGRU), from 0.047 to 0.039 (BiGRU-OE) and from 0.179 to 0.024 (ST-GCN). After scaling, BiGRU-OE is therefore *less* well calibrated than the BiGRU. Its low confidences are too low: Figure 7.2 shows that many of these predictions are right. This leads to extra questions, not to more wrong words.

![Calibration by method](../2_supporting_results/recognition_5fold/figures/28_reliability_by_method.png)

*Figure 7.2. Reliability diagrams of the uncertainty methods (final models).*

### 7.4 Rejecting unknown signs (RQ1)

| Configuration | Unknown signs accepted | Known signs accepted | Error, known signs only | Error at 20% unknown | Questions per 100 signs |
|---|---|---|---|---|---|
| BiGRU, accept threshold only (baseline) | 41.6% | 87.5% | 4.3% | 14.4% | 21.7 |
| BiGRU + unknown check | 41.4% | 87.5% | 4.4% | 14.5% | 21.7 |
| BiGRU + check + veto | 23.9% | 80.1% | 2.2% | 9.0% | 31.2 |
| BiGRU-OE, accept threshold only | 25.7% | 88.4% | 4.4% | 10.8% | 24.1 |
| BiGRU-OE + unknown check | 25.6% | 88.4% | 4.4% | 10.8% | 24.1 |
| **BiGRU-OE + check + veto (proposed)** | **13.9%** | 79.9% | **2.3%** | **6.4%** | 33.3 |

*Table 7.3. Policy results on 506 clips of 100 unknown test signs and all known clips. Questions assume 20% unknown signs.*

- **Unknown-sign training has a large effect.** It reduces wrong accepts from 41.6% to 25.7% without accepting fewer known signs.
- **The unknown check alone adds almost nothing.** Almost every sign it flags was already stopped by the accept threshold.
- **The veto alone reduces wrong accepts only to 23.8%.**
- **Together, the check and the veto reduce them to 13.9%.** A likely reason is that the veto removes many errors, so the accept threshold can be lower. The energy check then stops unknown signs that would otherwise pass.
- **The cost is more questions:** 33.3 per 100 signs instead of 21.7.

Of the unknown test signs, 56.3% are flagged as unknown, 29.8% are sent to the user and 13.9% are accepted. The energy score of BiGRU-OE separates known from unknown signs with an AUROC of 0.919, against 0.845 for the BiGRU.

The 5% error target is met for known signs (2.3%). It is not met when 20% of signs are unknown (6.4%). With 10% unknown signs the error is 4.2%.

![Unknown-sign rejection step by step](../1_novel_results/figures/novelty1_unknown_sign_ablation.png)

*Figure 7.3. Effect of each part on unknown-sign rejection.*

![Unknown score distributions](../1_novel_results/figures/novelty1_unknown_score_distributions.png)

*Figure 7.4. Scores of known and unknown signs.*

The final application model was trained on all known clips and checked on the same 506 unknown test clips through the application code. It accepted 15.8% ([table](../2_supporting_results/final_app_model_on_unknown_test_signs.csv)), against 42.7% for the original application model.

### 7.5 Learning from users (RQ3)

| Condition | Accuracy, start | Accuracy, end | Unknown accepted, start | Unknown accepted, end | Error at 20% unknown, end | Questions |
|---|---|---|---|---|---|---|
| A: BiGRU, retrained | 82.2% | 85.4% | 15.0% | 21.9% | 9.7% | 266 |
| B: BiGRU-OE, not retrained | 85.9% | 85.9% | 11.5% | 11.5% | 6.5% | 249 |
| C: retrained without unknown signs | 85.9% | 89.6% | 11.5% | 20.1% | 8.5% | 218 |
| **D: retrained with unknown signs (proposed)** | 85.9% | **89.0%** | 11.5% | **14.6%** | 7.6% | 240 |
| E: as D, random questions | 85.9% | 87.6% | 11.5% | 11.9% | 6.3% | 240 |

*Table 7.4. Human-in-the-loop simulation after 4 rounds, mean of 3 seeds.*

**True in all three seeds:**

- D accepts fewer unknown signs than C, by 4.0 to 6.9 percentage points.
- D is more accurate than B, by 1.6 to 5.2 points. Learning from users helps.
- D is more accurate than E, by 0.3 to 2.7 points. Asking about uncertain signs helps more than asking at random.

**Not supported:**

- D is not more accurate than C. C is 0.5 points higher on average, and the order changes between seeds.
- D does not accept the fewest unknown signs. B and E accept fewer.

Retraining therefore has a hidden cost. Without the unknown signs, the model becomes more accurate but accepts almost twice as many unknown signs (11.5% to 20.1%). Accuracy alone would not show this. Keeping the unknown signs in retraining reduces the loss but does not remove it.

**What the user does not see.** During the stream, D let 23 wrong words pass without a question, on average: 9 known and 14 unknown signs. E asked the same number of questions but let 117 pass, because its questions were not aimed at the doubtful signs.

**Forgetting.** With D, 1.5% of all test clips were right at the start but wrong at the end. In 1 of its 12 retraining steps the new model was rejected by the check.

**Effort.** D asked 240 questions for 636 signs. About 113 of them were about unknown signs. In 17 cases the right word was not in the list and had to be typed. The simulation counts marking a sign as unknown as one key press; in the application the user can also type the name of the new sign, which takes longer.

![Human-in-the-loop results](../1_novel_results/figures/novelty2_hitl_mean_of_3_seeds.png)

*Figure 7.5. Human-in-the-loop simulation, mean of 3 seeds. The vertical axes do not start at zero.*

### 7.6 Shorter word lists

| Method (BiGRU-OE) | Full set contains the right word | Mean size of full set | Words shown | Shown list contains the right word |
|---|---|---|---|---|
| Fixed top 5 | 97.1% | 5.00 | 5.00 | 97.1% |
| Conformal, one threshold | 98.1% | 3.62 | 2.41 | 96.9% |
| Conformal, one threshold per sign | 99.8% | 79.43 | 5.00 | 97.0% |
| **Conformal, clustered (used)** | **98.4%** | 5.29 | **2.67** | 96.9% |

*Table 7.5. Word lists for all known clips, target 98%.*

The user reads about half as many words, and the list contains the right word almost as often. The guarantee of 98% holds for the full set, not for the list on the screen, which has at most 5 words.

These numbers cover all known clips. The clips that the policy actually sends to the user are harder: the list then has 4.0 words on average and contains the right word in 86.2% of cases, against 87.2% for the fixed top 5. The benefit is a shorter list, not a more accurate one.

One threshold per sign does not work with so few clips: the sets contain almost all signs.

![Conformal word lists](../1_novel_results/figures/novelty3_conformal_word_lists.png)

*Figure 7.6. Conformal word lists.*

### 7.7 Robustness (RQ4)

**Camera angle.** Training with simulated camera angles costs a little accuracy on normal clips but gives a large gain when the camera is turned.

| Test condition (BiGRU) | Without camera training | With camera training |
|---|---|---|
| Normal clips | 91.8% | 89.5% |
| Turned 15° | 56.2% | 88.8% |
| Turned 30° | 27.1% | 85.3% |
| Turned 45° | 14.1% | 73.8% |
| Tilted up or down 20° | 21.3% | 83.5% |

*Table 7.6. Effect of camera-angle training.*

![Camera-angle training](../2_supporting_results/recognition_5fold/figures/N0_camera_augmentation_effect.png)

*Figure 7.7. Effect of camera-angle training.*

**Other conditions:**

| Condition | BiGRU | BiGRU-OE | ST-GCN |
|---|---|---|---|
| Normal clips | 89.5% | 90.3% | 84.1% |
| Turned 30° | 85.3% | 85.6% | 76.9% |
| Turned 60° | 50.2% | 39.4% | 29.1% |
| Camera distance (size × 0.6) | 89.2% | 89.7% | 83.7% |
| Slow signing (× 0.6) | 86.2% | 88.6% | 72.6% |
| Fast signing (× 1.5) | 87.8% | 89.3% | 80.6% |
| Landmark noise (0.02) | 84.8% | 83.2% | 10.3% |
| Hands missed in 60% of frames | 84.4% | 86.1% | 78.5% |
| 40% of frames dropped | 85.7% | 86.3% | 76.2% |

*Table 7.7. Accuracy under simulated conditions.*

BiGRU-OE stays close to its normal accuracy for moderate changes. It is weaker than the BiGRU for very large camera angles and strong noise. The ST-GCN fails under strong noise. Because the policy accepts only when both models agree, noise would then lead to more questions, not to more wrong words. **[TO DO: the policy itself was not measured under these conditions. Measure it or remove this sentence.]**

![Robustness](../2_supporting_results/recognition_5fold/figures/19_robustness.png)

*Figure 7.8. Robustness tests.*

### 7.8 Speed and size

| Model | Parameters | Size | Time per sign, 1 CPU thread |
|---|---|---|---|
| BiGRU | 0.56 M | 2.2 MB | 5.1 ms |
| BiGRU-OE | 0.56 M | 2.2 MB | 5.3 ms |
| ST-GCN | 1.07 M | 4.5 MB | 26.3 ms |

*Table 7.8. Speed and size, without MediaPipe.*

### 7.9 Comparison with earlier work

**[TO DO] The proposal reviewer asked for this comparison. The table is a start.** A direct comparison is difficult, because the works use different signs, data and tests.

| Work | Data | Task | Reported result | Reports reliability? |
|---|---|---|---|---|
| Haputhanthri et al. (2023) | 22 sentences | Sentences | 12.70% word error rate | [TO DO] |
| Charuka et al. (2023) | SSL50 | Words, few-shot | [TO DO] | [TO DO] |
| Abhishek and Sumanathilaka (2025) | SSL400 | Words | [TO DO] | [TO DO] |
| Neethamadhu (2025) | 64 SSL words | Words, transfer learning | Up to 8% gain | [TO DO] |
| Biolghini (2025) | 46 and 72 Italian signs | Words, unknown signs | [TO DO] | Yes |
| **This work** | SSL400, 83 signs + 299 unknown | Words, unknown signs, learning from users | 90.3% top-1; 13.9% of unknown signs accepted | Yes |

### 7.10 Summary of the evaluation

The table compares the evaluation planned in the proposal with what was done.

| Planned evaluation | Result (proposed system unless stated) | Status |
|---|---|---|
| Accuracy | 90.3% top-1, 97.1% top-5 | Done |
| Precision, recall, F1 (mean over signs) | 0.904, 0.897, 0.898 | Done |
| Inference time | 5.3 ms, and 26.3 ms for the second model | Done, without MediaPipe |
| Calibration: ECE, Brier score, reliability diagrams | Best method: temperature scaling (ECE 0.014 with the BiGRU, 0.039 with BiGRU-OE) | Done |
| Coverage and risk | 79.9% of known signs accepted, 2.3% of them wrong | Done |
| Unknown signs (added in this work) | 13.9% accepted, against 41.6% for the baseline | Done |
| Before and after retraining | 85.9% to 89.0% | Done, simulated user |
| Forgetting | 1.5% of test clips changed from right to wrong | Done, simulated user |
| User effort | 38 questions per 100 signs in the simulation | Partly. Time per answer not measured |
| Baselines: recognition only, no retraining, random questions | Table 7.3 and conditions B and E in Table 7.4 | Done |
| Ablation, part by part | Table 7.3 | Done |
| Camera angle, distance, speed, noise | Tables 7.6 and 7.7 | Done, simulated on landmarks |
| New signers, lighting, backgrounds | – | **[TO DO]** |
| Usability and user satisfaction | – | **[TO DO]** |

*Table 7.9. Planned evaluation and results.*

---

## 8. New findings

This section lists what the experiments showed. "New" means measured here for Sinhala Sign Language, and not found in the SSL work reviewed so far. Some of the effects are known from other fields; Section 9 separates them.

### 8.1 Unknown signs

**Finding 1. High accuracy does not make a recogniser reliable.** The BiGRU is right for 89.5% of known signs, but it accepts 41.6% of unknown signs as a wrong word. Accuracy alone hides this problem (Section 7.4).

**Finding 2. Signs with too few clips to learn are still useful.** Training with 99 of these signs, together with the cosine output layer, reduced wrong accepts from 41.6% to 25.7%. Accuracy did not fall (89.5% to 90.3%), and about the same share of known signs was accepted (87.5% and 88.4%). No new recordings were needed.

**Finding 3. The unknown check and the second model work best as a pair.** Added alone to BiGRU-OE, the check changes wrong accepts from 25.7% to 25.6%, and the veto to 23.8%. Together they reduce them to 13.9%.

**Finding 4. The best unknown score depends on the rest of the policy.** Without the second model, the nearest-neighbour score was best (24.0% against 25.6% for energy). With the second model, energy was clearly better (13.9% against 21.2%). The parts of a policy should therefore be chosen together, not one by one.

### 8.2 Learning from users

**Finding 5. Learning from users can make the system less safe while accuracy improves.** When BiGRU-OE was retrained without the unknown signs, accuracy rose from 85.9% to 89.6%, but accepted unknown signs rose from 11.5% to 20.1%. The increase appeared in all three seeds (5.9 to 11.9 points).

**Finding 6. Keeping the unknown signs in retraining limits this loss.** Accepted unknown signs then rose only to 14.6%, and were lower than in Finding 5 in all three seeds. The loss was reduced, not removed.

**Finding 7. Asking about doubtful signs is better than asking at random.** With the same number of questions, accuracy was higher in all three seeds (89.0% against 87.6% on average). The number of wrong words that passed without a question was 23 instead of 117.

### 8.3 Confidence, models and camera

**Finding 8. The simplest calibration method was the best.** Temperature scaling reduced the calibration error of the BiGRU from 0.106 to 0.014. MC Dropout increased it to 0.181 and needs 20 passes.

**Finding 9. The model that rejects unknown signs better is harder to calibrate.** After temperature scaling, the error was 0.039 for BiGRU-OE and 0.014 for the BiGRU. Better rejection and better calibration did not come together.

**Finding 10. Separate conformal thresholds per sign do not work with so few clips.** The word sets then contain 79 of the 83 words on average. Sharing thresholds between similar signs reduces this to 5.3 words, and the list on the screen to 2.7.

**Finding 11. A small change in camera angle can break a landmark recogniser.** At 30° the accuracy of the BiGRU fell from 91.8% to 27.1%. Training with simulated angles raised it to 85.3%, and cost 2.3 points on normal clips.

**Finding 12. On this small dataset the simpler recurrent model was better than the graph model.** The BiGRU was ahead of the ST-GCN in both comparisons (91.8% against 89.0%, and 89.5% against 84.1%). The weaker model was still useful as a second opinion.

### 8.4 How certain the findings are

| Findings | Basis | Certainty |
|---|---|---|
| 1, 2 | 5 folds, 506 clips of 100 unknown test signs; one seed, one division of the unknown signs | Good. Repeat with other divisions |
| 3, 4 | As above, but the energy score was chosen after the first test results had been seen (Section 11) | Medium. Needs a new division of the unknown signs |
| 5, 6, 7 | 3 seeds, same direction in each; simulated user | Good for the simulation, open for real users |
| 8, 9, 10, 12 | 5 folds, one seed | Good |
| 11 | 5 folds; camera angle simulated on landmarks | Medium. Needs real recordings |

---

## 9. Novelty of the research

### 9.1 Statement

The novelty of this thesis is a framework that joins three things for a low-resource sign language: rejecting unknown signs, asking the user, and learning from the answers *without losing the ability to reject*. The learning methods inside it are known. What is new is their combination, the use of leftover signs, and the measured results for Sinhala Sign Language.

### 9.2 Novelty points

| # | Novelty | Before this work | What this thesis adds | Main result | Strength |
|---|---|---|---|---|---|
| 1 | **Leftover signs teach rejection** | Signs with too few clips are usually left out. Outlier exposure exists for other data | The 299 leftover SSL400 signs train and test rejection, divided by sign, together with an energy check and a second-model veto | Unknown signs accepted: 41.6% to 13.9% | Strong, but repeat with a new division |
| 2 | **Learning from users that protects rejection** | Learning from users is judged by accuracy and forgetting | Rejection is measured after every round, and unknown signs stay in retraining | 14.6% accepted, against 20.1% without them; same direction in 3 seeds | Strong |
| 3 | **Word lists of changing length** | Fixed top-5 list, as in the proposal | Clustered conformal lists of 2–5 words for the user | 2.7 words instead of 5, with 96.9% against 97.1% | Medium |
| 4 | **Reliability evaluation for SSL** | SSL work reports mainly accuracy | Calibration, risk-coverage, unknown signs and robustness on SSL400 | Sections 7.3 to 7.7 | Medium |
| 5 | **One working system** | Separate methods | Accept / verify / unknown policy, feedback log and safe model update around a webcam application | Runs on a CPU | Supporting |

Points 1 and 2 are the main novelty.

### 9.3 Difference from the closest work

| Closest work | What it did | What is different here |
|---|---|---|
| Sinhala Sign Language studies (Section 2.1) | Recognition on a fixed vocabulary | Unknown signs, calibrated confidence and learning from users |
| Biolghini (2025) | Unknown-sign detection for Italian Sign Language, 46 and 72 signs, private data | Public data, leftover signs used for training, a second-model veto, and rejection measured after learning from users **[TO DO: read the full thesis and confirm]** |
| Kim et al. (2022), Miao et al. (2024), Gupta et al. (2025) | Unknown-class detection when new classes are added over time, on other data | Sign recognition with little data. New *clips* come from user answers, and the vocabulary stays the same |
| Bary et al. (2025) | Conformal prediction to support people in video action recognition | Lists of sign words, with very few clips per sign |

### 9.4 What is not claimed

- Outlier exposure, the energy score, temperature scaling, conformal prediction and replay are not new.
- This is not the first work on unknown signs in sign language, and not the first to show that continual learning can harm unknown-class detection.
- The results are not shown for other sign languages or for real users.

---

## 10. Discussion

### 10.1 Answers to the research questions

**RQ1: reliability.** The largest gains came from teaching the model with unknown signs and from requiring two models to agree. Together with the energy check they reduced the error among accepted words from 14.4% to 6.4% when one sign in five is unknown. Accuracy hardly changed (89.5% to 90.3%), which shows why accuracy and reliability must be reported separately.

**RQ2: uncertainty method.** Temperature scaling gave the best calibrated confidence and is almost free. MC Dropout was slower and worse calibrated for these small models.

**RQ3: learning from users.** Learning from verified answers improved accuracy by 3.1 points on average. It also weakened unknown-sign rejection, and keeping the unknown signs in retraining limited this. Forgetting was small because all old clips were used again. Class imbalance was not treated separately and is still open.

**RQ4: real-world conditions.** This is answered only in part. Camera angle, distance, speed and missing data were simulated on landmarks. New signers, lighting and backgrounds were not tested. **[TO DO: user study]**

### 10.2 What this means for low-resource sign languages

- **Small classes are useful.** In SSL400, 299 of 382 signs have too few clips to learn. Used as unknown signs, they make the system safer without any new recordings. Other small datasets have the same shape.
- **Users can help to collect data.** Each answer is a labelled example, and the user is asked mainly about signs the model finds difficult.
- **The hardware need is low.** The models are small, run on a CPU and store no video.

These points are expected to apply to other languages, but this was not tested.

### 10.3 The cost of safety

The proposed policy asks about one sign in three when 20% of signs are unknown. For a conversation this may be too many. The accept threshold can be changed to suit the use: fewer questions with more errors, or more questions with fewer errors. Which balance users prefer must be studied with real users.

### 10.4 Changes from the proposal

| Proposal | This work | Reason |
|---|---|---|
| ST-GCN as the only model | BiGRU as main model, ST-GCN as the second check | The BiGRU was more accurate, smaller and faster on the same folds |
| Class-balanced replay buffer | All old clips replayed, no balancing | The dataset is small enough to replay completely |
| Always show the top 5 words | 2 to 5 words | Shorter lists contain the right word almost as often |
| Accept or verify | Accept, verify or **unknown** | Unknown signs were the main source of wrong words |
| 384 signs | 83 known signs, 299 as unknown signs | Most signs have too few clips |
| Tests with new signers, lighting and backgrounds | Simulated camera angle, speed and noise | No signer labels in SSL400; recordings still to be made |
| Sentence generation and LLM | Not built yet | Supporting part only |

---

## 11. Limitations

1. **No signer labels.** The same person can appear in training and test clips. Accuracy for new signers may be lower than 90.3%.
2. **One main split.** The 5-fold results use one seed and one division of the unknown signs.
3. **One correction after seeing test results.** The policy first used the nearest-neighbour score, because the score had been chosen without the veto. The error was found after the first test results had been seen (21.2% of unknown signs accepted). Choosing the score with the veto active gives the energy score (13.9%). The rule uses only the *stream* signs, but a new division of the unknown signs is needed to confirm the result.
4. **Simulated user.** The simulated user always answers, and always correctly. Real users make mistakes and get tired.
5. **Calibration of BiGRU-OE.** Temperature scaling corrects it less well than the BiGRU (ECE 0.039 against 0.014). A more flexible calibration method may help.
6. **Simulation without the veto.** The human-in-the-loop experiment uses a simpler policy than the application, with the nearest-neighbour score and one conformal threshold. Its numbers must not be compared directly with Table 7.3.
7. **Error target.** The 5% target holds for known signs, but not when 20% of signs are unknown.
8. **Combined change.** The cosine layer and outlier exposure were tested together, so their separate effects are not known.
9. **Unknown signs come from the same dataset.** Other unknown movements, such as scratching the head, were not tested.
10. **Isolated signs only.** The hands must be lowered between signs. Left-handed signing was not tested.
11. **One language.** The framework was tested only on SSL.

---

## 12. Conclusion and future work

A recogniser with about 90% accuracy can still be unreliable, because it gives a wrong word for many signs it was never taught. This thesis presented a framework for Sinhala Sign Language that accepts, asks or says "unknown", and learns from the answers.

Signs with too few clips to learn were used to teach rejection. With an energy check and a second model, this reduced wrongly accepted unknown signs from 41.6% to 13.9%. The simulation showed that learning from users improves accuracy but can weaken rejection, and that keeping the unknown signs in retraining limits this loss.

**Future work:**

1. test with new signers, in different lighting and with different backgrounds;
2. study real users: number of questions, time, mistakes and satisfaction;
3. repeat the experiments with more seeds and other divisions of the unknown signs;
4. test the cosine layer and outlier exposure separately, and compare with more unknown-detection methods;
5. add new signs to the vocabulary from user feedback;
6. apply the framework to another low-resource sign language;
7. extend it to continuous signing and Sinhala sentences.

---

## References

**[TO DO] Check every entry against the original and change to the required style.**

*Sinhala Sign Language and background (from the proposal)*

- Abhishek, Y., Sumanathilaka, D. (2024). Deep Learning in Sinhala Sign Language Recognition: A Systematic Decade Review. https://doi.org/10.1109/ICICML63543.2024.10957797
- Abhishek, Y., Sumanathilaka, D. (2025). SSL400: A Comprehensive Word Level Dataset for Sinhala Sign Language Recognition. https://doi.org/10.1109/ICARC64760.2025.10962991
- Charuka, K., Wickramanayake, S., Ambegoda, T., Madhushan, P., Wijesooriya, D. (2023). Sign Language Recognition for Low Resource Languages Using Few Shot Learning. ICONIP 2023. https://doi.org/10.1007/978-981-99-8141-0_16
- Gedaragoda et al. (2023). A Static Sinhala Sign Language Translation Using MediaPipe and SVM Compared with Hybrid Model of KNN, SVM and Random Forest Algorithms. ICAC 2023. https://doi.org/10.1109/ICAC60630.2023.10417384
- Haputhanthri, H., Tennakoon, H., Wijesekara, M., Pushpananda, B., Thilini, H. (2023). Multi-modal Deep Learning Approach to Improve Sentence-level Sinhala Sign Language Recognition. ICTer 16, 21–30.
- NewsIn.Asia (2017). Sri Lanka to recognize sign language as an official language. https://newsin.asia/sri-lanka-recognize-sign-language-official-language/
- Neethamadhu, M. A. (2025). Sign Language Recognition in Low-Resourced Languages. Thesis, UCSC. https://dl.ucsc.cmb.ac.lk/jspui/handle/123456789/4923
- Perera, L. L. D. K., Jayalal, S. G. V. S. (n.d.). Sri Lankan Sign Language to Sinhala Text using Convolutional Neural Network Combined with Scale Invariant Feature Transform (SIFT).
- Punchimudiyanse, M., Meegama, R. G. N. (2017). Computer Interpreter for Translating Written Sinhala to Sinhala Sign Language. OUSL Journal 12. https://doi.org/10.4038/ouslj.v12i1.7377
- Sewwantha, R., Ginige, T. (2021). Mask Region-Based Convolutional Neural Networks (R-CNN) for Sinhala Sign Language to Text Conversion. https://doi.org/10.5121/csit.2021.111418
- Udugama, L. S. K., Nethsinghe, R., Southcott, J., Kularathna, S., Dhanapala, T. D. T. L., Alwis, K. A. C. (2024). Sign language usage of deaf or hard of hearing Sri Lankans. Journal of Deaf Studies and Deaf Education 29. https://doi.org/10.1093/deafed/enad055
- World Health Organization (n.d.). Deafness and hearing loss.

*Methods*

- Angelopoulos, A. N., Bates, S. (2021). A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv:2107.07511.
- Cho, K., et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. EMNLP.
- Chow, C. K. (1970). On Optimum Recognition Error and Reject Tradeoff. IEEE Transactions on Information Theory 16(1).
- Ding, T., Angelopoulos, A. N., Bates, S., Jordan, M. I., Tibshirani, R. J. (2023). Class-Conditional Conformal Prediction with Many Classes. arXiv:2306.09335.
- Gal, Y., Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. ICML.
- Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. NeurIPS.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML.
- Hendrycks, D., Gimpel, K. (2017). A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR.
- Hendrycks, D., Mazeika, M., Dietterich, T. (2019). Deep Anomaly Detection with Outlier Exposure. ICLR. arXiv:1812.04606.
- Liu, W., Wang, X., Owens, J. D., Li, Y. (2020). Energy-based Out-of-distribution Detection. NeurIPS. arXiv:2010.03759.
- Lugaresi, C., et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172.
- McCloskey, M., Cohen, N. J. (1989). Catastrophic Interference in Connectionist Networks: The Sequential Learning Problem. Psychology of Learning and Motivation 24.
- Sun, Y., Ming, Y., Zhu, X., Li, Y. (2022). Out-of-Distribution Detection with Deep Nearest Neighbors. ICML. arXiv:2204.06507.
- Yan, S., Xiong, Y., Lin, D. (2018). Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI.

*Closest related work*

- Bary, T., Fuchs, C., Macq, B. (2025). Conformal Predictions for Human Action Recognition with Vision-Language Models. arXiv:2502.06631.
- Biolghini, P. (2025). AI for inclusivity: a deep learning approach for Italian Sign Language Recognition. Master's thesis, Politecnico di Milano.
- Garcia-Ceja, E., Garcia-Banuelos, L., Jourdan, N. (2023). Conformal Prediction in Multi-User Settings: An Evaluation. arXiv:2312.05195.
- Gupta, S., et al. (2025). Out-of-Distribution Detection for Continual Learning: Design Principles and Benchmarking. arXiv:2512.19725.
- Kim, G., Ke, Z., Liu, B. (2022). A Multi-Head Model for Continual Learning via Out-of-Distribution Replay. arXiv:2208.09734.
- Miao, W., et al. (2024). OpenCIL: Benchmarking Out-of-Distribution Detection in Class-Incremental Learning. arXiv:2407.06045.

---

## Appendix A. Settings

| Setting | BiGRU / BiGRU-OE | ST-GCN |
|---|---|---|
| Optimiser | AdamW with one-cycle schedule | Same |
| Learning rate / weight decay | 0.002 / 0.01 | 0.001 / 0.0001 |
| Batch size / epochs | 64 / 80 | 64 / 80 |
| Label smoothing | 0.1 | 0.1 |
| Early stopping | None | None |
| Folds | 5, stratified by sign, seed 0 | Same folds |
| Cosine scale / outlier weight | 16 / 0.5 (BiGRU-OE only) | – |

| Change made to training clips | Range |
|---|---|
| Camera turn / tilt (70% of clips) | ± 20° / ± 10° |
| In-plane rotation | ± 10° |
| Size | 0.85–1.15 |
| Shift | ± 0.05 of the image |
| Speed | 80–120% |
| Hand removed | 10% of frames |
| Landmark noise | 0.003 |
| Mirroring | Not used, because it swaps the hands |

| Policy and human-in-the-loop setting | Value |
|---|---|
| Error target / certainty | 5% / 90% |
| Known signs that must pass the unknown check | 95% |
| Conformal error level | 2% |
| Words shown | 2–5 |
| Rounds / signs per round | 4 / 159 |
| Retraining | 15 epochs, learning rate 0.0005 |
| Allowed accuracy loss for a new model | 1 percentage point |
| Seeds | 0, 1, 2 |

## Appendix B. Files and how to repeat the work

| Content | Place |
|---|---|
| Main tables and figures | [1_novel_results](../1_novel_results) |
| Recognition, calibration and robustness | [2_supporting_results/recognition_5fold](../2_supporting_results/recognition_5fold) |
| BiGRU and ST-GCN comparison | [2_supporting_results/round1_bigru_vs_stgcn](../2_supporting_results/round1_bigru_vs_stgcn) |
| First ST-GCN study | [2_supporting_results/first_stgcn_study](../2_supporting_results/first_stgcn_study) |
| Application | [3_live_app](../3_live_app) |
| Code, data and trained models | [4_training](../4_training) |

The steps to run the application and rebuild the results are in the [README](../README.md).

---

## Notes for the author

**Delete this section before submission.**

### To do, most important first

| # | Task | Where |
|---|---|---|
| 1 | Test the final application with a live camera | Section 5 |
| 2 | Ask about ethics approval, then test with new signers, lighting and backgrounds, with a usability survey | RQ4, Sections 7.10 and 10.1 |
| 3 | Compare with published SSL work, as the reviewer asked | Section 7.9 |
| 4 | Write the full literature review and check all references | Section 2, References |
| 5 | Repeat the unknown-sign results with other seeds and splits | Section 11 |
| 6 | Build the small sentence and LLM demonstration, or agree with the supervisor to leave it out | Objective 4 |
| 7 | Redraw Figure 4.1 and measure the full delay of the application | Sections 4 and 5 |
| 8 | Cite the original application and check the SSL400 licence | Section 5 |
| 9 | Rewrite the text in your own words and follow the UCSC rules on format and use of AI tools | All |

### Sentences to avoid

- "We propose a new algorithm." The methods are known; the combination and the evaluation are the contribution.
- "This is the first ...", until the literature review is finished.
- "It works for other languages" or "for real users". Neither was tested.
- "The list contains the right word 98% of the time." This is true for the full set, not for the list on the screen.
- "D is the most accurate" or "D is the safest" in the human-in-the-loop results.

How each reviewer comment is answered is in [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md), Section 5.
