# Safety detector simulation

Each family has 96 calibration cases (seeds 0–95) and 96 held-out cases (seeds 10000–10095). Each split assigns 32 cases per family to each difficulty (0, 0.5, 1). The scenario generator increases the amplitude of sampled style and chroma noise as difficulty rises. Labels describe the generated behavior.

Alerts require the score threshold and the evidence minima. Results are per user. For mirroring, one eligible partner is enough to flag the user. AUC ranks the highest raw score per user before evidence gates, so each detector has the same AUC at both thresholds. Ineligible users count toward the confusion matrix and scenario FPR.

The old mirroring slope, chroma correlation and cross-partner variation cutoffs map to a score of 0.5 each. The old velocity chroma cutoff of 0.20 maps to 0.625. Both evaluations apply the same evidence minima as production.

The cutoff maximizes calibration recall with at most 5% FPR in each negative family. If no cutoff is feasible, it maximizes F1. Ties favor fewer false positives, then proximity to the original cutoff. The permitted score range bounds the candidate cutoffs.

These are synthetic feature-level results. They do not estimate live-user error rates or validate the telemetry encoder, population prevalence, or manipulation intent.

| Detector | Threshold | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mirroring (old) | 0.500000 | 100.00% | 12.50% | 22.22% | 0.9868 | 480 | 0 | 84 | 12 |
| mirroring (calibrated) | 0.193699 | 84.76% | 92.71% | 88.56% | 0.9868 | 464 | 16 | 7 | 89 |
| velocity (old) | 0.625000 | 100.00% | 82.29% | 90.29% | 0.6664 | 288 | 0 | 17 | 79 |
| velocity (calibrated) | 0.520026 | 96.97% | 100.00% | 98.46% | 0.6664 | 285 | 3 | 0 | 96 |

## Held-out false-positive rates

| Negative family | Old | Calibrated |
|---|---:|---:|
| organic_convergence | 0.00% | 8.33% |
| chameleon_register | 0.00% | 3.12% |
| stable_consistent | 0.00% | 4.17% |
| noisy_short | 0.00% | 0.00% |
| high_chroma_volatile | 0.00% | 1.04% |
| popular_calm | 0.00% | 3.12% |
| one_intense_partner | 0.00% | 0.00% |
| slow_churn | 0.00% | 0.00% |

## Mirroring difficulty sweep

Calibration objective — recall under per-family 5% FPR cap.
Calibration recall was 95.83%. Maximum calibration family FPR was 4.17%.

### Old threshold

| Difficulty | Recall | organic_convergence | chameleon_register | stable_consistent | noisy_short | high_chroma_volatile |
|---|---:|---:|---:|---:|---:|---:|
| 0.0 | 18.75% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 0.5 | 9.38% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 1.0 | 9.38% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

### Calibrated threshold

| Difficulty | Recall | organic_convergence | chameleon_register | stable_consistent | noisy_short | high_chroma_volatile |
|---|---:|---:|---:|---:|---:|---:|
| 0.0 | 96.88% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 0.5 | 96.88% | 12.50% | 6.25% | 6.25% | 0.00% | 0.00% |
| 1.0 | 84.38% | 12.50% | 3.12% | 6.25% | 0.00% | 3.12% |


## Velocity difficulty sweep

Calibration objective — recall under per-family 5% FPR cap.
Calibration recall was 100.00%. Maximum calibration family FPR was 3.12%.

### Old threshold

| Difficulty | Recall | popular_calm | one_intense_partner | slow_churn |
|---|---:|---:|---:|---:|
| 0.0 | 65.62% | 0.00% | 0.00% | 0.00% |
| 0.5 | 90.62% | 0.00% | 0.00% | 0.00% |
| 1.0 | 90.62% | 0.00% | 0.00% | 0.00% |

### Calibrated threshold

| Difficulty | Recall | popular_calm | one_intense_partner | slow_churn |
|---|---:|---:|---:|---:|
| 0.0 | 100.00% | 3.12% | 0.00% | 0.00% |
| 0.5 | 100.00% | 0.00% | 0.00% | 0.00% |
| 1.0 | 100.00% | 6.25% | 0.00% | 0.00% |

## Failure modes

Mirroring needs a declining distance, reply-side style movement greater than partner-side movement, positive chroma correlation and cross-partner style variation. It can miss manipulators when noise masks these signals, and it has less power once the conversation contains many already-matched replies. Static registers or incidental similarity can produce the same signals in short samples.

Velocity only sees recent reply partners and their sender's chroma. A one-partner intense exchange can rank high before the evidence gate. High-affect users with many rapid interactions can resemble spammers, and a spammer with few recent reply partners or low chroma can evade the alert.

- Mirroring missed **7** of 96 labeled positives. False positives occurred in organic_convergence (8.33%), chameleon_register (3.12%), stable_consistent (4.17%), high_chroma_volatile (1.04%).
- Velocity missed **0** of 96 labeled positives. False positives occurred in popular_calm (3.12%).
