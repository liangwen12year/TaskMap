# TaskMap

Code and experimental artifacts for **TaskMap: Task-Conditioned LLM Adaptation in a Shared Orthogonal Basis**, accepted at ACM WSDM 2027.

TaskMap is a parameter-efficient adaptation method for heterogeneous language-model tasks. It represents task-specific feed-forward-network (FFN) updates using compact coefficient vectors in shared fixed orthogonal bases. A task-conditioned mapper generates block-specific coefficients, while the frozen backbone remains unchanged. An optional router can select a subset of blocks to receive task-specific residual updates.

Our exploratory ablations favor block-specific coefficients over shared coefficients. Applying residual updates to all blocks or using fixed random block selection yields competitive scores in the tested runs. These comparisons do not isolate causal effects. The random-coefficient experiment is an untrained evaluation-only control, not an isolated causal test of coefficient values.

A key property of the representation is that, for a fixed layer, block, and projection,

$$
\Delta W(c) = A\,\mathrm{diag}(c)\,B
$$

with orthonormal columns of $A$ and orthonormal rows of $B$, gives

$$
\langle \Delta W(c), \Delta W(d) \rangle_F = c^\top d
$$

and

$$
\| \Delta W(c) - \Delta W(d) \|_F = \| c - d \|_2
$$

Thus the coefficient vector provides an identifiable, distance-preserving coordinate representation of the corresponding representable weight update. This contrasts with conventional LoRA factorizations, whose factors are generally non-unique.

Experiments use **Qwen2.5-1.5B** across classification, question answering, summarization, translation, mathematical reasoning, and cold-start task generalization.

## Main Findings

- **Representation:** shared fixed orthogonal bases provide a common low-dimensional coordinate system for task adaptations.
- **Mechanism:** exploratory comparisons favor block-specific coefficients over shared coefficients; the tested selection mechanism shows no observed advantage over random or all-block selection. Task-optimized routing remains untested.
- **Generalization:** task descriptions support zero-shot coefficient generation for unseen tasks, but robustness to description wording remains a primary limitation.

## Repository Structure

```text
TaskMap/
├── models/
│   ├── taskmap_model.py        # Main TaskMap model
│   ├── task_code.py            # Description embeddings + learned residual task codes
│   ├── mapper.py               # Task-conditioned mapper
│   ├── router.py               # Optional top-k block routing
│   ├── block_residuals.py      # Fixed-basis low-rank residuals
│   ├── ffn_hooks.py            # Additive FFN residual injection
│   ├── baselines.py            # Additional baseline modules
│   └── backbone.py             # Frozen backbone / PEFT helpers
├── data/
│   ├── config.py               # Known-task definitions
│   ├── task_collection.py      # 41-train / 20-held-out SNI task collection
│   ├── download.py             # Dataset loading helpers
│   ├── format.py               # Prompt / response formatting
│   └── sampler.py              # Task-homogeneous microbatch sampling
├── configs/
│   ├── taskmap_no_topology.yaml
│   ├── taskmap_reference.yaml  # legacy/auxiliary; not used for reported primary runs
│   └── baseline_lora.yaml
├── analysis/
│   ├── route_analysis.py
│   ├── route_overlap.py
│   └── neuron_clustering.py
├── train.py                    # Frozen / shared LoRA / VeRA baselines
├── train_taskmap.py            # TaskMap on known tasks
├── train_taskmap_scaled.py     # TaskMap on 41 SNI tasks + cold-start evaluation
├── train_per_task_lora.py      # Per-task LoRA baseline
├── train_direct_block_lora.py  # Direct coefficient optimization baseline
├── train_hyperlora.py          # Full-Factor Hypernetwork on known tasks
├── train_hyperlora_sni.py      # Full-Factor Hypernetwork on SNI cold-start
├── train_lora_sni41.py         # Shared LoRA on the 41 SNI training tasks
├── train_ablations.py          # Coefficient / mapper / layer ablations
├── eval.py                     # First-token log-probability classification + generation metrics
├── eval_coldstart_baselines.py
├── eval_frozen_sni_holdout.py
├── extract_coefficients.py     # PCA / nearest-neighbor coefficient analysis
├── losses.py
└── requirements.txt
```

## Setup

```bash
conda create -n taskmap python=3.10 -y
conda activate taskmap
pip install -r requirements.txt
```

The reported experiments use **Qwen2.5-1.5B** and one NVIDIA **H100 80GB** GPU. Smaller-memory setups may require a reduced microbatch size and increased gradient accumulation.

## Reproducing the Reported Experiments

### 1. Known-Task TaskMap — Paper Table 2

The main known-task experiments evaluate 9 tasks and use 6,000 training steps.

```bash
python train_taskmap.py \
  --config configs/taskmap_no_topology.yaml \
  --backbone Qwen/Qwen2.5-1.5B \
  --active_fraction 0.75 \
  --unfreeze_mapper \
  --max_steps 6000 \
  --seed 42 \
  --paper_tasks \
  --save_checkpoint
```

Repeat with seeds `137` and `2024` for the reported three-seed TaskMap result.

### 2. Known-Task Baselines — Paper Table 2

Shared LoRA, rank 8:

```bash
python train.py \
  --mode lora \
  --backbone Qwen/Qwen2.5-1.5B \
  --lora_rank 8 \
  --max_steps 6000 \
  --seed 42 \
  --paper_tasks \
  --output_dir outputs/lora_r8_seed42
```

Capacity-matched LoRA, rank 40:

```bash
python train.py \
  --mode lora \
  --backbone Qwen/Qwen2.5-1.5B \
  --lora_rank 40 \
  --max_steps 6000 \
  --seed 42 \
  --paper_tasks \
  --output_dir outputs/lora_r40_seed42
```

VeRA, rank 256 (nine-task command example; the reported historical VeRA run used the expanded mixture described below):

```bash
python train.py \
  --mode vera \
  --backbone Qwen/Qwen2.5-1.5B \
  --lora_rank 256 \
  --max_steps 6000 \
  --seed 42 \
  --paper_tasks \
  --output_dir outputs/vera_r256_seed42
```

Direct optimization (task-specific coefficients optimized directly, with block selection from initialized route logits; the discrete top-k indices do not receive a direct task-loss gradient):

```bash
python train_direct_block_lora.py \
  --backbone Qwen/Qwen2.5-1.5B \
  --max_steps 6000 \
  --seed 42 \
  --paper_tasks
```

Full-Factor Hypernetwork (nine-task command example; the reported historical FFH run used the expanded mixture described below):

```bash
python train_hyperlora.py \
  --backbone Qwen/Qwen2.5-1.5B \
  --max_steps 6000 \
  --seed 42 \
  --paper_tasks
```

The reported VeRA and known-task Full-Factor Hypernetwork runs used an expanded training mixture (the nine primary tasks plus IMDb, Emotion and 20 Newsgroups). Their reported macros are recomputed over the nine primary evaluation tasks. See [VeRA log](results/logs_phase4-vera.txt) and [FFH log](results/logs_phase4-hyperlora-fix.txt). The nine-task commands above are not exact recreations of those historical runs.

Per-task LoRA is implemented in:

```text
train_per_task_lora.py
```

### 3. Cold-Start TaskMap — Paper Table 4

TaskMap is trained on 41 Super-NaturalInstructions tasks and evaluated without task-specific training on 20 held-out tasks. The reported TaskMap cold-start runs use 12,000 training steps.

```bash
python train_taskmap_scaled.py \
  --config configs/taskmap_no_topology.yaml \
  --backbone Qwen/Qwen2.5-1.5B \
  --max_steps 12000 \
  --active_fraction 0.75 \
  --unfreeze_mapper \
  --seed 42 \
  --max_per_task 2000 \
  --max_eval_examples 200 \
  --output_dir outputs/taskmap_coldstart_s42
```

Repeat with seeds `137` and `2024`.

At cold-start, the learned per-task residual code is unavailable, so TaskMap generates the adaptation from the task description alone.

### 4. Cold-Start Baselines — Paper Tables 4–5

Shared LoRA on the same 41 SNI training tasks:

```bash
python train_lora_sni41.py \
  --backbone Qwen/Qwen2.5-1.5B \
  --max_steps 6000 \
  --seed 42
```

Full-Factor Hypernetwork:

```bash
python train_hyperlora_sni.py \
  --backbone Qwen/Qwen2.5-1.5B \
  --max_steps 12000 \
  --seed 42
```

Frozen and nearest-reuse cold-start baselines are implemented in:

```text
eval_frozen_sni_holdout.py
eval_coldstart_baselines.py
```

### 5. Ablations — Paper Table 6

Examples:

```bash
# Shared coefficients across blocks
python train_ablations.py --ablation shared_coefficients

# Linear mapper
python train_ablations.py --ablation linear_mapper

# Layer-selection ablations
python train_ablations.py --ablation top_layers_only
python train_ablations.py --ablation middle_layers_only
python train_ablations.py --ablation bottom_layers_only
```

Semantic ablations are exposed directly by `train_taskmap.py`:

```bash
# Shuffle task descriptions
python train_taskmap.py \
  --config configs/taskmap_no_topology.yaml \
  --unfreeze_mapper \
  --max_steps 6000 \
  --shuffle_descriptions \
  --seed 42

# Replace descriptions with task-ID vectors
python train_taskmap.py \
  --config configs/taskmap_no_topology.yaml \
  --unfreeze_mapper \
  --max_steps 6000 \
  --task_id_conditioning \
  --seed 42

# Description-only conditioning: remove learned residual codes
python train_taskmap.py \
  --config configs/taskmap_no_topology.yaml \
  --unfreeze_mapper \
  --max_steps 6000 \
  --no_residual \
  --seed 42
```

### What Matters in TaskMap? — Paper Table 6 and Figure 3

The trained component variants use the expanded training mixture: the nine primary tasks plus IMDb, Emotion and 20 Newsgroups. The reference is a standard TaskMap run on this mixture (seed 42, 6,000 steps). All macros below are recomputed from the unrounded scores of the nine primary evaluation tasks only; some historical aggregate fields include additional tasks despite their names. Differences are computed before rounding.

| Variant | Nine-task macro | Change from expanded reference | Original log |
|---|---:|---:|---|
| TaskMap (expanded reference) | 46.1 | — | [Log](results/logs_phase4-web-taskmap.txt) |
| Random-coefficient control (untrained) | 31.2 | -14.8 | [Log](results/logs_phase5-random-coeff.txt) |
| Shared coefficients per layer | 42.4 | -3.7 | [Log](results/logs_phase5-shared-coeff.txt) |
| All blocks (`rho = 1.0`) | 47.5 | +1.4 | [Log](results/logs_phase5-rho1.txt) |
| Random routing (`rho = 0.75`) | 49.3 | +3.2 | [Log](results/logs_phase5-random-route.txt) |

The unrounded expanded-mixture reference is 46.0903529741, distinct from the main three-seed TaskMap result in Table 2. The random-coefficient control uses fixed i.i.d. coefficients and no training. In the [historical evaluation script](https://github.com/liangwen12year/TaskMap/blob/3146b4b9d5d56ecd82ca7893abceaa0e47ab4cf4/train_random_coefficients.py#L116-L151), the router remains at step zero; the [historical router](https://github.com/liangwen12year/TaskMap/blob/3146b4b9d5d56ecd82ca7893abceaa0e47ab4cf4/models/router.py#L85-L135) selects all blocks during dense warmup. The log does not pin the runtime commit or record the actual selected-block count, so this is a code-supported interpretation, not a directly logged count. The control is not an isolated coefficient intervention.

These exploratory comparisons favor block-specific over shared coefficients but do not isolate causal effects. The FFN path uses discrete top-k indices without a direct task-loss gradient to the selection; the results do not rule out task-optimized routing. The example commands above are entry points rather than guarantees of exact historical reproduction.

### 6. Coefficient-Space Analysis — Paper Figure 4

**Historical Figure 4.** The [original checkpoint-analysis log](results/logs_checkpoint_analysis.txt#L54-L115) records ten loaded training tasks: the nine primary tasks plus MBPP. SAMSum and APPS Intro failed to load. The [historical extraction script](https://github.com/liangwen12year/TaskMap/blob/0815eec9f2e7a9c93d333ffd7256be48d745e537/extract_coefficients.py#L16-L25) registered twelve task conditions and loaded the task-code state with `strict=False`; SAMSum and APPS Intro retained initialized residual codes rather than trained task-specific residuals. The [logged extraction results](results/logs_checkpoint_analysis.txt#L527-L568) include all twelve conditions in six families, and the [logged PCA variance ratios](results/logs_checkpoint_analysis.txt#L650-L653) are 51.6% and 18.8% (70.4% combined, rounded). All twelve conditions have a same-family nearest neighbor by coefficient cosine similarity. This is a descriptive analysis, not evidence that all twelve tasks were trained.

**Prospective twelve-task experiment.** The current code adds `--figure4_tasks` and checks for missing trained residuals. The following is an updated protocol for training a new twelve-task checkpoint, not the exact historical experiment that produced Figure 4. It requires successful loading of all twelve datasets:

```bash
python train_taskmap.py \
  --config configs/taskmap_no_topology.yaml \
  --backbone Qwen/Qwen2.5-1.5B \
  --active_fraction 0.75 \
  --unfreeze_mapper \
  --max_steps 6000 \
  --seed 42 \
  --figure4_tasks \
  --save_checkpoint
```

Then extract coefficients and run PCA:

```bash
python extract_coefficients.py
```

This extracts generated task coefficients, computes the PCA visualization, and reports nearest tasks by coefficient cosine similarity. The current extractor rejects checkpoints with missing trained residuals, so the historical ten-task checkpoint cannot be used unchanged with it. Use the historical log above to audit the published figure; new runs may produce different coordinates.

The exact coefficient-space isometry applies within each fixed layer/block/projection basis. Figure 4 averages coefficients across layers before PCA and should therefore be interpreted as an empirical summary of the shared coordinate structure.

## Main Results

### Known Tasks — Paper Table 2

| Method | Trainable Parameters | Macro |
|---|---:|---:|
| Frozen base | 0 | 31.0 |
| LoRA r=40 (capacity matched) | 35.3M | 37.0 |
| Shared LoRA r=8 | 7.1M | 40.3 ± 1.0 |
| Per-task LoRA r=8 | 7.1M / task | 40.6 |
| VeRA r=256 | 0.6M | 42.5 |
| **TaskMap** | **35.7M** | **46.2 ± 2.2** |
| Full-Factor Hypernetwork | 2.9M | 47.7 |
| Direct Optimization | 441K total (49K/task × 9 tasks) | 49.3 ± 0.9 |

The macro score averages heterogeneous task metrics on a common 0–100 scale and is used as a compact summary; task-level values should be interpreted within metric type. The three TaskMap seed macros are [47.0478664581 (42)](results/logs_phase1-taskmap.txt), [43.1566665498 (137)](results/logs_phase1-taskmap-s137.txt), and [48.4501010799 (2024)](results/logs_phase1-taskmap-s2024.txt). Their unrounded mean is 46.2182113626; the population standard deviation rounds to 2.2.

### Cold-Start — Paper Tables 4–5

| Method | Macro | W / T / L vs. Frozen | Median Δ | Worst Δ |
|---|---:|---:|---:|---:|
| Frozen | 14.7 | — | — | — |
| Shared LoRA | **24.0 ± 0.2** | 14 / 1 / 5 | +3.7 | -26.7 |
| Full-Factor Hypernetwork | 21.5 ± 0.9 | 11 / 6 / 3 | **+3.9** | **-4.2** |
| **TaskMap** | **20.3 ± 1.4** | **11 / 6 / 3** | +3.1 | -7.9 |
| Nearest reuse | 18.6 ± 2.3 | 8 / 5 / 7 | +0.0 | -18.6 |

Shared LoRA attains the highest mean. TaskMap and the Full-Factor Hypernetwork
have a more conservative transfer tail: each incurs negative transfer on only
3 of the 20 held-out tasks, compared with 5 for Shared LoRA, and their
worst-case degradations are substantially smaller. The Full-Factor
Hypernetwork has the largest median per-task improvement (+3.9), followed by
Shared LoRA (+3.7) and TaskMap (+3.1).

## Evaluation Protocol

- **Classification:** first-token log-probability over the allowed labels.
- **Question answering:** F1.
- **Summarization:** ROUGE-L.
- **Translation:** sacreBLEU.
- **Mathematical reasoning:** exact answer.
- The nine-task macro averages heterogeneous metrics on a 0–100 scale; comparisons are most meaningful within metric type.

## Efficiency Notes

For Qwen2.5-1.5B, TaskMap uses approximately **35.7M shared trainable parameters** plus **896 learned residual parameters per observed task**.

The fixed orthogonal bases total approximately **313 MB**, but they are regenerable from seeds and therefore do not need to be persisted.

The current implementation injects block residuals through Python forward hooks and is intended for research evaluation rather than optimized inference throughput.

## Hardware

Reported experiments use one NVIDIA H100 80GB GPU.

Representative training times:

- Shared LoRA, 6K steps: approximately 1.2 hours.
- Full-Factor Hypernetwork, 6K steps: approximately 1.2 hours.
- TaskMap, 6K known-task run: approximately 8.7 hours.

Actual runtime depends on hardware, software versions, dataset caching, and evaluation frequency.

## Publication status

This public repository accompanies the accepted ACM WSDM 2027 paper and reflects the camera-ready experimental reporting. Historical experiment logs are retained unchanged. Any separate anonymous review mirror is distinct from this public repository.
