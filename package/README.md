# llm_planner

Active learning with two surrogate models, where a planner decides which model chooses the next
measurements.

Two surrogates are trained on the same measurements and predict the same response (normalized turn-on
voltage):

- **DKL**: deep-kernel learning, a Gaussian process on features learned from the structural-image patch
  around each pixel. Its id in code, options and folder names is `dkgp`.
- **GPR**: Gaussian process regression on the pixel coordinates. Its id is `gpr`.

Each pixel has exactly one patch and one coordinate. At any time one model is the *driver*: it picks the
next pixel as the unmeasured pixel with the lowest μ − βσ.

## The three policies

| `--policy` | Who drives |
|---|---|
| `llm` | An LLM planner names the driver for each block of 5–10 measurements |
| `dkgp` | DKL drives every measurement |
| `gpr` | GPR drives every measurement |

Under every policy both models are refit after each measurement, and both predict each new pixel before
it is measured. The records of the three policies therefore have the same content and can be compared
directly.

## Install

```bash
uv pip install -e package            # from the project root, into the project environment
```

The LLM policy needs a local [Ollama](https://ollama.com) server with the planner model (default
`gpt-oss:120b`). `python -m llm_planner check` confirms that the server and model are reachable. The
`dkgp` and `gpr` policies need no LLM.

The data file is found as `Model Data/cur_mat_analysis_with_defect.npz` in the working directory or any
parent. Override it with `--data-path` or `$LLM_PLANNER_DATA`.

## Use

A tutorial notebook, `package/examples/llm_planner_tutorial.ipynb`, walks through everything below with short
runs: the problem, the two models, a run without an LLM, an LLM-planned run and what the planner saw and
decided, human guidance, the response maps, and replay.

Command line:

```bash
python -m llm_planner run --policy llm dkgp gpr --seeds 0 1 2 3   # finished runs are skipped
python -m llm_planner run --policy dkgp --seeds 0                 # DKL only
python -m llm_planner run --policy gpr --seeds 0                  # GPR only
python -m llm_planner show --policy llm --seed 0                  # blocks, drivers, hypotheses
python -m llm_planner replay --policy llm --seeds 0               # both models' maps after every step
```

Python:

```python
import llm_planner as lp

out = lp.run_experiment(seed=0, policy="llm")                 # or "dkgp" / "gpr"
lp.run_many(["llm", "dkgp", "gpr"], seeds=[0, 1, 2, 3], n_jobs=12)
arrays, log = lp.load_run("llm", 0)
```

Options (`run_experiment` keyword, and the matching `run` flag):

| Option | Default | Meaning |
|---|---|---|
| `patch_size` | 20 | Edge of the DKL image patch in pixels. It also sets the pool: every pixel around which a patch fits (31 × 31 = 961 pixels for 20, 39 × 39 = 1521 for 12, on the 50 × 50 image) |
| `target` | `defect` | Response map of the run; see *Response maps* below |
| `beta` | 5.0 | Exploration weight in μ − βσ, the same for both models |
| `n_initial` | 20 | Randomly chosen starting pixels; the run seed sets them |
| `n_acquisitions` | 100 | Measurements chosen by the driver (the *steps* of a run) |
| `epochs` | 2000 | Training epochs for each model fit |
| `first_driver`, `first_block` | `dkgp`, 5 | LLM policy only: driver and length of the first block |
| `planner_options` | | LLM policy only: `model`, `host`, `think`, `equal_sections` (flags `--model`, `--host`, `--think`, `--equal-sections`), and in Python also `temperature`, `seed`, `num_ctx`, `timeout`, `retries` |

Give `patch_size` and `target` to `load_run`, `load_fields`, `show`, `replay` and `note` as well, because
results are stored per patch size and per response map.

### Response maps

The structural image, the pool and both models' inputs are the same for every response map.

| `--target` | Response map | Results folder |
|---|---|---|
| `defect` (default) | `von_mat_defect`: the turn-on voltage map with the injected defect | `patch<P>/` |
| `no_defect` | The same map without the defect. It is rebuilt from the stored curves by subtracting the injected defect current and reading the turn-on voltage with the same settings, so it equals the `defect` map away from the defect (beyond about 8.5 pixels from its centre) | `patch<P>_no_defect/` |
| `von_mat` | The stored `von_mat`. It has no defect either, but was extracted with other settings (lower current threshold, different smoothing) and differs from the other two maps everywhere | `patch<P>_von_mat/` |

Use `no_defect` as the control for the `defect` experiments: the two runs then differ only in the response
near the defect. For `no_defect` and `von_mat` the evaluation masks mark where the defect is in the
`defect` map.

## How one run works

1. `n_initial` random pixels are measured and both models are fitted to them.
2. The driver picks the unmeasured pixel with the lowest μ − βσ.
3. Both models' predictions for that pixel are recorded, then the pixel is measured. Each step therefore
   gives one prediction error per model that was made before the model saw the value, whichever model
   chose the pixel.
4. Both models are trained again from scratch on all measured pixels, and the loop returns to step 2.

Model settings (`FIT_SETTINGS` in `surrogates.py`; fitting is done by `engagegp.fit_dkgp`):

| Model | Input | Settings |
|---|---|---|
| DKL | Flattened image patch (`patch_size`² values) | Fully connected feature extractor to 4 latent dimensions, Gaussian process on the latent features |
| GPR | (x, y) coordinate scaled to [0, 1] | No feature extractor |

Both use the `engagegp` defaults for training: Adam, learning rate 10⁻⁴ for the feature extractor and
10⁻² for the Gaussian-process hyperparameters. No hyperparameters were tuned. The random seed of every
fit is fixed by the run seed and the number of measurements, so a run can be reproduced exactly.

## How the LLM policy decides

The run is divided into blocks of 5 to 10 steps with one driver each. The first block is driven by
`first_driver`, because no prediction errors exist before any step is made. At the end of each block,
code builds an evidence packet from measured pixels only and sends it, with a fixed instruction text, to
the model. The planner is never shown the response map. The packet holds:

- `run_state`: measurements so far, budget left, current driver, β, the lowest response found and where,
  and each model's mean error so far
- `notebook`: the planner's earlier blocks, each with its driver, length, hypothesis, expectation and
  what actually happened (each model's mean error in the block, where the measurements went, the lowest
  value measured)
- `initial_measurements`: location and value of the random starting pixels
- `error_history`: for every step, its location, driver, measured value, and each model's prediction and
  error
- `regional_summary`: the pool divided into 3 × 3 regions. For each region it gives the number of
  measured and unmeasured pixels, each model's mean error, how often each model was the better
  predictor, the lowest measured response, and how much the two models' current predictions disagree
  over the unmeasured pixels
- `largest_disagreements_unmeasured`: the five unmeasured pixels where the two predictions differ most
- `next_proposals`: the three pixels each model would pick next, with its prediction and uncertainty and
  the other model's prediction there

The model replies with `driver`, `block_length` (5–10), `hypothesis` (why this driver, naming regions)
and `expectation` (what should be observed if the hypothesis holds). The instruction text
(`SYSTEM_PROMPT` in `planners.py`) describes the experiment, the two models and the packet. It gives no
switching rules or thresholds, and code does not override or calibrate the choice.

With `--equal-sections` (`planner_options={"equal_sections": True}`) one sentence is added to the
instruction text, right after the description of the sections: "The sections of the evidence packet are
listed in no particular order, and each section has equal weight." Nothing else changes. Such runs are
stored apart, in `llm_equal_sections/`, and are read back with `--tag equal_sections`
(`tag="equal_sections"` in Python).

The model is called through Ollama's chat endpoint with the reply constrained to a JSON schema,
temperature 0, a fixed sampling seed, reasoning effort `medium` and a context of 32,768 tokens. Code
validates the reply and clips the block length to 5–10 and to the remaining budget. An invalid reply is
retried twice with a different sampling seed; if every attempt fails, the current driver is kept for 5
steps and the block is flagged `fallback`.

## Human input (optional)

The LLM policy can take input from a person through three channels. All are optional and none of them
blocks: the run never waits for a person, and with no input the planner decides from the evidence alone.

| Channel | How to provide it | What the planner sees |
|---|---|---|
| Standing guidance | `--guidance "text"` or `--guidance-file FILE` | The text, at every decision |
| Live notes | `--live`, then append lines to the run's `seed=NNN.human.txt` (or `python -m llm_planner note "text" --seed N`) | Each note from the next block boundary on, with the measurement count at which it arrived |
| Planner questions | `--live`; answer with a line starting `answer:` (or `note --answer "text"`) | Its earlier questions, each with the answer or marked unanswered |

```bash
python -m llm_planner run --policy llm --seeds 0 --guidance "the response ignores image contrast near the ridges" --live
python -m llm_planner note "check the lower right" --seed 0          # while it runs
python -m llm_planner note --answer "yes, keep going" --seed 0
python -m llm_planner show --policy llm --seed 0 --tag human         # afterwards
```

The planner is told to treat human input as advice from someone who knows the sample: to follow it
unless the measured evidence clearly contradicts it, and to say in its hypothesis whether it followed
the advice and, if not, why. Human input changes which model drives and for how long. It never selects
pixels directly.

With `--live`, each run keeps a status file `seed=NNN.live.txt` up to date with the last block, the next
decision and any open question. The planner may ask at most one question at a time, and only when the
answer would change its choice. A question that is not answered by the next block boundary is shown to
it as unanswered and the run carries on. For repeatable tests, `--schedule FILE` replays timed input:
`[{"at": 45, "note": "..."}, {"at": 60, "answer": "..."}]` (`at` = number of measured pixels).

Runs with human input are stored apart, in `<policy>_human/` (or `<policy>_<tag>/` with `--tag`), and
their logs record every note, question and answer. Without any of these options the instruction text
and the evidence packet are exactly those of an unguided run. Enabling the channel adds a short section
to the instruction text, so an enabled-but-silent run is not guaranteed to make the same decisions as an
unguided one.

In Python: `lp.run_many(["llm"], [0], human={"standing": "...", "live": True, "schedule": [...]})`.

## Records

By default runs are written to `analysis/llm_planner_results/patch<P>/<policy>/` in the project, where
`<P>` is the patch size (`patch<P>_<target>/<policy>/` for a response map other than `defect`). Each run has two files, and a third after `replay`:

| File | Content |
|---|---|
| `seed=NNN.npz` | The arrays listed below |
| `seed=NNN.log.json` | Settings, the block-by-block notebook, and for the LLM policy every evidence packet, reply, reasoning text and timing |
| `seed=NNN.fields.npz` | Written by `replay`: `mean_dkgp` and `mean_gpr`, each model's predicted map over the whole pool after the initial fit and after every step (shape: steps + 1 by pool size) |

Arrays in `seed=NNN.npz` (`<m>` is `dkgp` or `gpr`):

| Array | Content |
|---|---|
| `selected_idx` | Pool index of every measured pixel in order, the initial random ones first |
| `driver_per_step`, `block_per_step` | Driver (0 = DKL, 1 = GPR) and block number of each step |
| `measured` | Measured response at each step |
| `pred_<m>`, `sigma_<m>`, `abs_err_<m>` | Each model's prediction, uncertainty and error at each step, made before the measurement |
| `rmse_pool_<m>`, `rmse_core_<m>`, `rmse_defect_<m>` | Error of each model's map after the initial fit and after every step: over the whole pool, the feature core, and the defect region |
| `final_mean_<m>`, `final_std_<m>` | Each model's map and uncertainty at the end of the run |

`replay` refits both models along the recorded sequence of measurements, with no planner calls, and
checks the result against the stored `rmse_pool_<m>`. Use it when an analysis needs the maps at every
step, for example the error in a region that was not stored. Load the maps with
`lp.load_fields(policy, seed, patch_size=P)`.

### Evaluation regions

`load_problem` returns two masks over the pool. They are used only to score the maps and are never shown
to a planner.

| Mask | Definition |
|---|---|
| `defect_mask` | The defect region: a disc around the centre of the injected feature (`defect_center`, radius `defect_radius`) that holds every pixel where the response was changed. For the project data this is radius 6 pixels around (x = 35, y = 20), 113 pool pixels at patch size 12 |
| `core_mask` | The core of the feature only: pixels where the injection weight exceeds half its maximum (21 pixels) |

`rmse_defect_<m>` is stored by runs made after the disc definition was added. For earlier records,
compute it from the replayed maps.

## Experiments in this project

The planner study uses 12 × 12 patches, β = 5, 20 initial pixels, 100 steps, and seeds 0–19 for each of
the three policies, without human input:

```bash
python -m llm_planner run --policy dkgp gpr --seeds $(seq 0 19) --patch-size 12 --n-jobs 20
python -m llm_planner run --policy llm --seeds $(seq 0 19) --patch-size 12 --n-jobs 10
python -m llm_planner replay --policy llm dkgp gpr --seeds $(seq 0 19) --patch-size 12 --n-jobs 20
```

On the 20-core workstation used here, one DKL-only or GPR-only run takes 10–20 minutes. LLM runs are
limited by the model server, which answers one request at a time: ten runs in parallel take about 75
minutes. The records are in `analysis/llm_planner_results/patch12/`. The notebook, figure scripts and
figures built from them are in `outputs/`.

A second set of LLM planner runs on the defect map adds `--equal-sections` to the LLM command above; its
records are in `analysis/llm_planner_results/patch12/llm_equal_sections/`.

The control study repeats the same runs on the map without the defect, by adding `--target no_defect` to
each command. Its records are in `analysis/llm_planner_results/patch12_no_defect/`.

## Layout

```
package/
  llm_planner/
    data.py         pool, both models' inputs, response maps, evaluation masks
    surrogates.py   fitting, prediction, mu - beta*sigma proposals
    evidence.py     the evidence packet
    planners.py     the three policies; instruction text for the LLM
    human.py        optional human input: standing guidance, live notes, planner questions
    experiment.py   one run; save / load; replay; run many in parallel
    cli.py          python -m llm_planner run | show | replay | note | check
  examples/
    llm_planner_tutorial.ipynb   tutorial notebook (executed; its short runs go to analysis/llm_planner_tutorial/)
  tests/            fast tests (no model fits, no LLM calls): pytest package/tests
```
