# Running Pramaan on Kaggle

Upload `kaggle_notebook.ipynb` (**New Notebook → File → Import Notebook**) and work
down the cells. This file is the reference for what bites you.

---

## The three settings that stop everything

Right-hand panel → **Notebook options**:

1. **Internet: On.** Off by default. Without it the Hugging Face download fails with
   a confusing DNS error. Enabling it requires a **phone-verified** Kaggle account —
   do this first, because verification is not instant.
2. **Accelerator: GPU T4 x2.** Two T4s give the sharding fallback if 4-bit misbehaves.
3. **Persistence: Files only.** So `/kaggle/working` survives a restart.

Then **Add-ons → Secrets** → new secret named exactly `HF_TOKEN`, pasted from
<https://huggingface.co/settings/tokens>, and **ticked for this notebook**.

You must separately have accepted the gate at
<https://huggingface.co/bharatgenai/Patram1.5-7B>. Access is granted immediately,
but the model will not download until you do.

---

## Why the T4 needs special handling

| | Patram 1.5 | Kaggle T4 |
|---|---|---|
| Weights, BF16 | **14.5 GiB** | 16 GB total |
| KV cache | **0.5 MiB/token** (no GQA) | — |
| BF16 support | assumed by the model card | **none** — T4 is Turing, sm75 |

14.5 GiB of weights plus ~1.5 GiB of KV cache per page does not fit in 16 GB, and
the model card's `torch_dtype=bfloat16` silently produces garbage or errors on sm75.

`src/patram.py` handles both: `recommend_load()` inspects compute capability and
free memory, picks **FP16 + 4-bit NF4** on a T4, and if quantising the custom
remote code fails it retries **sharded across both T4s**. You don't have to choose.

To override: `python eval.py --run --mode shard` (or `4bit`, `8bit`, `full`).

**Expect 6–12 s per model call.** At the `fast` profile (12 calls/page), 150 pages
is roughly 2–4 hours.

---

## Session limits, and why they don't hurt you

* ~9 h per interactive session, ~30 h GPU per week.
* `/kaggle/working` (20 GB) persists. `/kaggle/temp` does not.

The notebook puts **model weights in `/kaggle/temp`** (16 GB, disposable) and the
**answer cache in `/kaggle/working/pramaan-cache`** (a few MB, persisted).

So the full run is **resumable**: every cached call is skipped on restart. If the
session dies three hours in, re-run the sweep cell and it picks up where it stopped.
Never let the cache live in `/kaggle/temp`.

### Avoiding the 16 GB re-download
Each new session re-downloads the weights (5–15 min). If you'll run several
sessions, do it once and save the weights as a private **Kaggle Dataset**, then
attach it and set `PATRAM_MODEL=/kaggle/input/<your-dataset>/Patram1.5-7B`.
`MODEL_ID` already reads that environment variable.

---

## Order of operations

```
cell 1   GPU + internet check          ← fix problems here, not later
cell 2   pip install                   ← RESTART SESSION if transformers upgraded
cell 3   token + paths
cell 4   git clone  ← already points at heller007/pramaan
cell 5   corpus + mock run             ← proves the harness, no GPU needed
cell 6   first model load (download)   ← 5-15 min
cell 7   smoke run, 8 pages
cell 8   inspect_replies.py            ← READ IT. Do not skip.
cell 9   full sweep                    ← resumable
cell 10  zip cache + results
cell 11  --from-cache check            ← the judges' path
```

**Cell 8 is the one people skip and regret.** It prints Patram's actual replies next
to what the parsers extracted. If `_REFUSAL_PAT` doesn't match how Patram really
phrases refusals, the abstention signal reads zero everywhere and the headline
finding evaporates — and you'd have paid for a whole sweep to learn it.

---

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| `OSError: ... is not a valid model identifier` | gate not accepted, or token not ticked | accept the gate; re-tick the secret |
| DNS / connection errors on download | Internet off | Notebook options → Internet: On |
| `CUDA out of memory` on load | tried to load unquantised | `--mode 4bit` |
| OOM partway through the sweep | KV cache growth | `--profile fast`, and restart to clear fragmentation |
| `probability tensor contains inf/nan` | BF16 on a T4 | `--mode 4bit` forces FP16 compute |
| Everything accurate but all signals zero | parser mismatch | run `inspect_replies.py`, widen the patterns |
| `bitsandbytes` import error | upgraded transformers without restarting | restart the session |

---

## Getting results out

Cell 10 writes `/kaggle/working/pramaan-cache.zip` and `pramaan-results.zip`.
Download both from the **Output** panel, unzip into the repo, and commit —
**including `cache/`**. That committed cache is what makes

```bash
python eval.py --from-cache
```

reproduce every table on a judge's laptop with no GPU and no access to the gated
weights. The rules say non-reproducible results score zero on Results (25 points),
and the judges' environment will not look like Kaggle.
