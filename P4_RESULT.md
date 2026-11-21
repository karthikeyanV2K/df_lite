# P4 craft run - verdicts

Source tree: `data\p4_read`  
Target steps: 45000  final step: 45000  complete: True  
Read session: `karthikeyanv2k/p4-craft-s3-read`  

| prediction | measured | threshold | verdict |
|---|---|---|---|
| V1 val loss | craft 3.2787, base 3.5340, delta -0.2553 | craft <= 3.35, delta <= -0.15 | PASS |
| V2 DDP speedup | 1.944x, 21,270 tok/s, 19.3 h projected | >= 1.6x, <= 22 h | PASS |
| V3 resume continuity | registered 100-step jump +0.0170 nats | <= 0.05 | PASS |
| V4 stop fix | 0/3200 newline (0.000%, Wilson [0.000%, 0.120%]) | <= 1% | PASS |

## G3 resume continuity (per boundary)

The registered estimator is a 100-step mean on each side. With `log_every 50` that is 2 log lines, and it is the primary verdict. Longer windows and a 2,000-step window are reported because single-step loss noise near the boundary (about 0.11 nats either way) exceeds the 0.05 threshold, so the window choice alone can flip this verdict.

| boundary | registered (100 steps) | 150 steps | 250 steps | 500 steps | 2,000 steps |
|---|---|---|---|---|---|
| step 24150 -> 24200 | +0.0170 PASS | +0.1163 FAIL | +0.0502 FAIL | +0.0273 PASS | -0.0318 |

A broken resume (lost optimizer/scaler/RNG state) would show a persistent upward jump; the 2,000-step means instead show the loss continuing to fall across the boundary, and the LR schedule is continuous by construction (step-indexed cosine).

## V6 reversal read (descriptive)

| model | pooled L8 exact |
|---|---|
| craft | 0.000 |
| base | 0.000 |

P3 context, same read set and same cells: the 44M base scored 0.000 at L8, the two CPT arms scored 0.195-0.205 (d1) and 0.322-0.329 (d0). The craft model has had no CPT on these tasks, so 0.000 is the outcome the design predicts, and no threshold was registered on it either way. What the run contributes here is that the read is *runnable and clean* on a 126M model: 3,200/3,200 non-empty predictions, and the model picks up the `Reverse:` surface format without performing the reversal. Cell-level rates are in `p4_eval/reversal_read.json`.

## Cost and quota

| session | wall clock | outcome |
|---|---|---|
| s1 (v7) | 11.01 h | COMPLETE: fresh start, probe + stop smoke, 24,168 steps, clean stop, ckpt + both RNG files |
| s2 (v1) | 9.47 h | ERROR after the last step: 24,168 -> 45,000 steps, ckpt written, read cell died on ModuleNotFoundError |
| s3 (v1, runaway) | 0.17 h | CANCELLED: pushed without its kernel source (Kaggle rejects an errored source); would have trained from scratch |
| s3 (v3) | 0.08 h | ERROR: dataset checkpoint found and sha-verified, then KeyError in the probe-absence fallback |
| s3 (v4) | 0.21 h | COMPLETE: no training, registered read only |
| **total** | **20.94 h** | about 70% of the 30 h weekly pool |

Kaggle bills wall-clock per session, not per GPU, so 2x T4 costs the same as 1x T4. Training itself is 10.83 h (s1) + 9.38 h (s2) = 20.21 h of the total; probe, stop smoke, input verification, the registered read and two small failures account for the other 0.73 h. The only pure waste is the cancelled runaway (0.17 h).

## V5 samples (descriptive, verbatim)

These are free completions with **no stop set**: the model may and does emit newlines here. That is not a V4 failure - V4 measures the batch-generation stop set on the reversal read, which is a different code path. Both properties are expected and are recorded separately.

**1. prompt** `The history of the Roman Empire begins`  
~~~text
 twenty years after the death of the emperor.
- The Roman legends
|B. Ecclesiastical History :
The Romans occupied the point where the Roman Empire emerged on their account. Giuseppe nearest the fortress rules, during his inauguration on July 4. He is accompanied in his journey to the city of Guernica, after which Epiphanius (titular Gaius) put himself in charge of procession. Twenty-eight brother …
~~~

**2. prompt** `In a small village by the sea,`  
~~~text
Adelil was the daughter of a small Christian family of M.H., who had her first wife from a site Musinga Peak by a Hacienda Trang.
Adelil was, for many years, ardent supporter of Robert Frost who was JoAnn Allen Cousin's first political friend. Together they invested plentifully in public funds. On January 9th, 1797 Frost was elected president of the Alien and Commercial Party (apparently the norma …
~~~

**3. prompt** `The scientist looked at the data and said,`  
~~~text
"This one was multi-dimensional, it turned out to be a real big hoot. We just started. We got over $40 million of equipment from orbiters, five partners nationally, more than anything."
Yes, Obama bonfird the science expert
Here's a sneaky bonus:
- Japan has surpassed 100 "dots" in its newest plans to launch this space raft into space. Clearly, the matter is getting complicated as to how that woul …
~~~

**4. prompt** `Once upon a time, there was a`  
~~~text
 total ing of the Yame testament boys. While this account of time has changed over time and that is true, it appears that the YM have a wide story in Genesis 8:1-6 to begin with, to be radical will ultimately expand the pattern. The story was repeated over many different contexts. It defines a category that was involved in a very complex and complex situation, and a more specific explanation is no …
~~~

**5. prompt** `The capital of France is`  
~~~text
 to the enna of Abraham and Esau. Today the average Iceland sheet is more than 2000 mm, go down – the extremes are chronic and extremes are hard to resolve. In fact/ designation for a city can be used in postespread decisions about property and fogging up to manage the upper floors of the cities. The city is varies in the degree of divergence, roughness, and scale of the land, the capital, managem …
~~~

All 20 greedy and 20 temperature-1.0 completions are in `p4_eval/samples.json`, unfiltered and untruncated.

## Provenance

- probe: `probe.json`
- val loss: `p4_eval/val_loss.json`
- reversal read: `p4_eval/reversal_read.json`
- session state: `SESSION_STATE.json` (kernel karthikeyanv2k/p4-craft-s3-read)

Registered thresholds are from `P4_PREREG.json`; amendments A1-A6 are recorded there and are not applied silently here.
