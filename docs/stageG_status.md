# Stage G status (kept current; the history is in stageG_log.md)

Last updated: 11-07 19:52

**Server crash Fri 11-06 ~21:20; rebooted Sat 10:53 onto kernel 7.0.0-42 without an NVIDIA module, so no GPU until the driver is installed (needs sudo: `sudo apt update && sudo apt install nvidia-driver-595-open linux-modules-nvidia-595-open-generic-hwe-24.04`, then `sudo modprobe nvidia`).** Every GPU job below waits for that; T = the time the driver comes back.

GPU rule (Ryan 11-06): from Saturday morning every GPU job (training, fits, probe scoring) runs on GPU 0 and GPU 1 stays free, until he says otherwise.

## Models

| Plain name | Bundle | Output plane | How trained | State |
|---|---|---|---|---|
| Warm-started control | c_b3w2f_ema | XTCAVF | old lineage, fine-tuned | done |
| Old-frame from-scratch model | c_f_ema | XTCAVF | from scratch, 300 epochs | done 11-06 09:41 |
| Early MFFF model | c_g_early_ema | MFFF | warm-started from the control, 40 epochs | done 11-06 01:24 |
| BC20 fine-tuned MFFF model | c_g_bc20_ema | MFFF | early MFFF model + 20 epochs with the BC20 block | done 11-06 09:10 |
| From-scratch MFFF model | c_g_scratch_ema | MFFF | from scratch, 200 epochs, pool + BC20 block | stopped by the crash at epoch 92 (last checkpoint epoch 91); resumes on GPU 0 when the driver is back |

## Queue

Times are estimates.

| Where | Job | Tag | Start | End |
|---|---|---|---|---|
| GPU 1 | Kept free | | | |
| CPU (100 workers) | Conformal calibration set, deployed-model box (1000 independent simulations; twobunch-s2e-rl conformal/, branch conformal) | narrow_uniform_2026-11-06 | Fri 17:28; server crash Fri ~21:20 with 400 of 1001 injector beams done (all 400 checked and kept); resumed Sat 19:39 | Sun ~04:00-06:00 |
| CPU (6 workers) | Reproduction check for that set (4 training rows re-run, must match exactly) | repro_check_2026-11-06 | Fri 17:28 | done 18:44, passed: all 4 rows bit-for-bit identical |
| GPU 0 | Old-frame from-scratch model, joint fit, streak free (was on GPU 1 at the crash, no result; re-run from the start, alongside the training) | E300+E331_B_F3b_f | T + 3 min | T + ~3-4 h |
| GPU 0 | From-scratch MFFF model training, resumed from epoch 91 (108 epochs left at 6.3-7.0 min / epoch, slower while the fit above shares the GPU) | xtcav24g_mfff_scratch200 | T | T + ~12.5-14 h |
| GPU 0 | Then: export, Bmad-probe scores, from-scratch MFFF model's E331 fit, streak bounded | E331_G_scratch_vb10 | T + ~13-14 h | T + ~15-16.5 h |
| GPU 0 | Then: from-scratch MFFF model, joint E300 + E331 fit, streak bounded | E300+E331_B_G_scratch_vb10 | T + ~15-16.5 h | T + ~17.5-19.5 h |

Scripts after the crash: scripts/stageG_resume_parallel.sh (Ryan's 11-07 order: the old-frame fit alongside the training), detached, pid 89460, waiting for the GPU driver; log results/stageF/logs/stageG_resume_after_crash.log. T = when the driver is back. The conformal session's scripts/stageG_resume_after_crash.sh (old-frame fit last) is suspended, pid 87667 (SIGSTOP); Ryan decides whether to remove it (`kill -KILL 87667`). If it is resumed after the training has started, its guard makes it exit. Logs in results/stageF/logs/.

## Results so far

| Fit | Model | Image loss (E300 / E331) | Streak |
|---|---|---|---|
| Joint E300 + E331, streak bounded | BC20 fine-tuned MFFF model | 0.3372 (0.632 / 0.281) | -7 % |
| Joint E300 + E331, streak bounded | Old-frame from-scratch model | 0.3423 (**0.587** / 0.296) | -9 % |
| Joint E300 + E331, streak bounded | Widebox model | 0.3508 (0.606 / 0.302) | -8 % |
| Joint E300 + E331, streak bounded | Warm-started control | 0.3520 (0.601 / 0.305) | -8 % |
| Joint E300 + E331, streak free | Warm-started control | 0.3404 (0.608 / 0.290) | -38 % |
| E331 only, streak bounded | BC20 fine-tuned MFFF model | 0.2882 | -7 % |
| E331 only, streak bounded | Early MFFF model, five new inputs held | 0.2879 | -7 % |
| E331 only, streak bounded | Old-frame from-scratch model | 0.3031 | -9 % |
| E331 only, streak bounded | Widebox model / warm-started control | 0.3067 / 0.3087 | -8 % |
| E331 only, streak free | **Old-frame from-scratch model** | **0.2719** | -47 % |
| E331 only, streak free | Warm-started control | 0.2911 | -40 % |

- Bmad check of the BC20 model's E331 fit (done 14:20): the sextupole pull is mostly not real. Image distance to the measured images, lower is better:

| Machine state | Bmad, fit's streak | Bmad, nominal streak | Surrogate |
|---|---|---|---|
| Old frame (golden sextupoles), reset | 1.26 | 1.29 | 1.14 |
| Old frame, fitted (warm-started control, streak -40 %) | 0.88 | 1.24 | 0.71 |
| MFFF (04-15 readback sextupoles), reset | 1.63 | 1.64 | 1.55 |
| MFFF, fitted (BC20 model, streak -7 %) | 1.27 | 1.29 | 0.70 |

  The surrogate claims a 55 % improvement, Bmad sees 22 %. At nominal streak Bmad rates the golden reset and both fitted states the same (1.24-1.29); only the -40 % streak gets Bmad to ~0.9. Bmad matches E331 worse at the machine's readback sextupoles than at the S2E golden ones (not yet isolated from the launch quads and correctors).

## Terms

- E331 fit: fit to the E331 runs only. Joint fit: one shared machine state fitted to E300 and E331 together.
- Streak bounded: the TCAV streak calibration may move at most +-10 %. Streak free: a soft 10 % prior only (it went to -40 % before).
- Reset state: every fitted knob back at its prior centre (for E331: the 04-15 readbacks and the 05-01 06:40 FF printout).
- Witness / drive length ratio: surrogate bunch length divided by Bmad's at the same settings (1.00 = right).
