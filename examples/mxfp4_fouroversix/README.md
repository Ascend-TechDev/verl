# MXFP4 FourOverSix: MSE/MAE experiments

Last updated: 2026-11-27.

This implements the Ascend-style, block32 E2M1 + E8M0 **fake-QDQ**
FourOverSix algorithm in paired verl / vllm-ascend feature branches.
It does not introduce packed FP4 kernels or establish a model-quality result.

## Configuration contract

The existing scale field gains one value; the metric field is new:

| Field | Supported values | Default |
| --- | --- | --- |
| mxfp4_scale_alg | standard, tfs, cx, fouroversix | standard |
| mxfp4_scale_metric | mse, mae | mse; inactive for legacy algorithms |

For C01, use W4A8, torch backend, rint rounding, group size 32, no MBS,
no rotation and empty fallback_layers. Both actor and rollout must agree.
Unknown rollout QAT fields are rejected, including misspelled metric names.
The paired training validator checks both sides before workers start.

The initial version rejects non-divisible FP4 reduction axes before padding.
Legacy algorithms retain their existing padding and numerical behavior.
Actor expert fallback_layers is not implemented in the baseline; C01 rejects
nonempty fallback ranges instead of allowing different actor/rollout coverage.

Each block constructs two exponents from log2(amax/6) and log2(amax/4).
Nearest exponent rounding, including its epsilon and odd-exponent midpoint
rule, follows Ascend/msmodelslim commit
[f24cdfe](https://github.com/Ascend/msmodelslim/blob/f24cdfe0695de7165a102fd5f6ecb7753cbc0ade/msmodelslim/core/quantizer/impl/fouroversix.py).
Both actual FP4 reconstructions are scored in the original FP32 value domain.
MSE or MAE selects one candidate; exact ties select /6. Zero blocks use scale 1.
Finite E8M0 codes are 0..254 (exponents -127..127); code 255 is reserved.
Invalid inputs, exponents, reconstructions and scores fail, without clamping.

The numerical core and golden fixture are mirrored byte-for-byte in both
repositories. Numerical guards use torch._assert_async, without per-block
item() or device-dependent Python conditionals. Native NPU operator support,
performance and graph behavior must be checked in the target runtime.
A failed device assertion is fatal to that run; do not reuse its context.

## Implementation boundaries

- Pure numerical core: verl/utils/qat/mxfp4_fouroversix.py.
- Existing QDQ/config/probe/dense/MoE adapters carry the selected metric.
- Dense and MoE DGRAD start independently from pre-QDQ master weights,
  following the lab backward-operand fix merged on 2026-11-28.
- Dense WGRAD activation operands start from the original input, independently
  of FPROP QDQ. Backward transforms run on demand; the old cache flag is accepted
  for configuration compatibility and no longer selects a forward-time cache.
- WGRAD remains an A8/gradient path, without converting dW to FP4.
- Rollout retains its existing in-place cache and invalidate/refresh lifecycle.
- Offline statistics, I/O and model-scoped capture are outside the numerical core.
- The optional packed-MoE observer is attached only for eager BF16 calibration;
  no production observer, global collector or new runtime environment switch is installed.

## CPU development checks

Manage the test environment with uv. The Windows development run uses
Python 3.12 and torch 2.7.1+cpu, with pytest, hydra-core, safetensors,
numpy, pyarrow, transformers, accelerate, ray, tensordict and codetiming.
This CPU subset is not a replacement for the paired NPU deployment environment.

From the verl repository, using the interpreter of the uv-managed environment:

~~~bash
python -m pytest tests/utils/test_mxfp4_fouroversix_cpu.py \
  tests/utils/test_mxfp4_fouroversix_integration_cpu.py \
  tests/utils/test_mxfp4_fouroversix_experiments_cpu.py \
  tests/utils/test_mxfp_quant_cpu.py tests/utils/test_mxfp_moe_cpu.py \
  tests/utils/test_mxfp_probe_cpu.py tests/utils/test_mxfp_qat_vllm_ascend.py \
  tests/workers/config/test_engine_config_on_cpu.py -q

python examples/mxfp4_fouroversix/run_rollout_cpu_checks.py \
  --rollout-root /path/to/vllm-ascend
~~~

The latter isolates only the logger/plugin entry point to run actual rollout
formula/cache modules without an NPU engine. It also verifies exact paired
payload/scale/QDQ parity, bridge settings, MoE layout and fixture/core hashes.
It is explicitly not an engine or NPU integration test.

For the native runtime, use the real installed framework and run:

~~~bash
python -m pytest tests/utils/test_mxfp4_fouroversix_npu.py -q
# In the vllm-ascend worktree, with the actual vLLM/NPU dependencies:
python -m pytest tests/ut/quantization/test_mxfp8_fake_quant.py \
  tests/ut/quantization/test_mxfp4_fouroversix.py -q
~~~

A skipped NPU test is not NPU acceptance. Multi-device synchronization, actual
Qwen3-30B-A3B execution and compile/cudagraph behavior remain hardware gates.

## Freeze data

Use the original BF16 checkpoint and a training parquet. First inspect its
schema and choose the actual full reference-answer field; do not guess it.
The token manifest stores the exact IDs, response mask and KL prediction positions.

~~~bash
python -m examples.mxfp4_fouroversix.prepare_data \
  --train /data/gsm8k/train.parquet --tokenizer /models/Qwen3-30B-A3B \
  --answer-field extra_info.answer --template-kwargs '{"enable_thinking":false}' \
  --calibration 128 --held-out 128 --seed 20261127 --output /runs/c01/data
~~~

The answer field and template options above are examples to be confirmed against
the actual task. Every duplicate of a held-out prompt is removed from
train_excluding_held_out.parquet. Official test data is not used for selection.
Prompt/response limits default to 512/512; truncation and EOS handling are recorded.

## E1: frozen weights

~~~bash
python -m examples.mxfp4_fouroversix.scan_weights \
  --checkpoint /models/Qwen3-30B-A3B --output /runs/c01/e1 \
  --targets /runs/c01/actual_target_names.json --chunk-blocks 32768 \
  --axes fprop dgrad_master
~~~

targets is a JSON array of exact checkpoint parameter names verified against
the actual runtime target modules. Without it, selection is exploratory
shape/regex discovery, clearly labeled in manifest.json.
Rank-3 weights require explicit --expert-layout ENK or EKN; the layout is
never inferred from dimensions. Shards and individual experts are streamed.
The dgrad_master axis now matches the independent Dense and MoE backward
weight source. Optional --sequential-dgrad reproduces the old Dense double-QDQ
recipe only as a historical diagnostic with arm-specific inputs; it is not the
current training path and must not be pooled with dgrad_master.

coverage.json lists exclusions and unsupported entries. The run fails on
incomplete comparison unless explicitly allowed; non-finite master weights
always invalidate the run. Optional --hash-weights fingerprints all shard
contents; otherwise file path/size/mtime identity is recorded.
The comparison shares candidate QDQ, so its joint timing is not a per-arm benchmark.

## E2/E3: common-input layer errors and full-model teacher forcing

Load each arm in a separate process from the same local checkpoint. QAT is
applied on the empty model before accelerate dispatch, preserving dispatch hooks.
The Qwen3 head is evaluated in token chunks instead of retaining full-sequence
vocabulary logits. BF16 saves only the frozen sampled KL positions.

~~~bash
python -m examples.mxfp4_fouroversix.eval_teacher_forcing \
  --checkpoint /models/Qwen3-30B-A3B --data /runs/c01/data/held_out.jsonl \
  --arm bf16 --npu-patch --capture-layers --output /runs/c01/bf16-heldout

for arm in standard mse mae; do
  python -m examples.mxfp4_fouroversix.eval_teacher_forcing \
    --checkpoint /models/Qwen3-30B-A3B --data /runs/c01/data/held_out.jsonl \
    --arm "$arm" --npu-patch --reference /runs/c01/bf16-heldout \
    --output "/runs/c01/$arm-heldout"
done

python -m examples.mxfp4_fouroversix.summarize \
  /runs/c01/bf16-heldout/layer_output_metrics.jsonl \
  --output /runs/c01/e2-summary.json --bootstrap 2000
~~~

Run the calibration split first to freeze implementation, layer lists and
statistics, then repeat the locked protocol on held-out data.
The capture callback calculates X_eff (W_hat-W)^T from the same BF16 reference
inputs and dispatch; it persists only scalar per-prompt/module/expert statistics.
FP32 propagated weight error is primary; actual BF16 operator differences are
reported separately. Unvisited experts have no E2 evidence.
Full-model E3 allows each arm's own routing on the same fixed token sequence.

NLL scores all response tokens with the causal shift. KL is P_BF16 || P_arm,
using full vocabulary at the frozen selected positions; argmax agreement uses
those same sampled positions. CPU FP64 accumulates statistics and vocabulary
chunks. Reference data/checkpoint mismatch or an incomplete reference run fails.

replay_layers can alternatively consume saved operator bundles:

~~~json
{"sample_id":"prompt-hash","module":"model.layers.0.mlp.up_proj","expert":0,"bundle":"inputs.safetensors","input_key":"input","weights":"weights.safetensors","weight_key":"weight","weight_layout":"EKN","input_is_a8":false}
~~~

Paths are relative to the JSONL manifest. An optional mask_key selects valid rows.
Inputs are actual dispatched [rows,K]; weight layouts NK, ENK and EKN are explicit.

~~~bash
python -m examples.mxfp4_fouroversix.replay_layers \
  --manifest /captures/operators.jsonl --output /runs/c01/replay --device npu:0
~~~

Summaries aggregate numerators and element counts, reject duplicate logical
shards, keep module/expert tails, and use prompt-level paired bootstrap.
Do not choose MSE solely because it minimizes weight MSE. Retain both when E2
and E3 disagree or the paired difference interval does not establish a direction.

## Cost and short QAT

~~~bash
python -m examples.mxfp4_fouroversix.benchmark_quantization \
  --device npu:0 --dtype bfloat16 --rows 1024 --columns 2048 \
  --output /runs/c01/qdq-cost.json
~~~

This reports production fake-QDQ latency including guards, not native FP4 GEMM speed.
Per-arm trials use identical shapes, values, dtype, warmup and synchronization.

Export VLLM_ASCEND_ROOT, MODEL_PATH, TRAIN_FILE, VAL_FILE, DATA_MANIFEST and RUN_ROOT.
Use the prepared filtered training parquet and held_out.parquet. Configure the
actual visible NPUs after checking the machine mapping. In the paired worktrees:

~~~bash
ARM=mse SEED=0 STEPS=3 CONFIG_ONLY=1 \
  bash examples/mxfp4_fouroversix/run_qwen3_30b_a3b_fsdp2.sh

ARM=mse SEED=0 STEPS=3 \
  bash examples/mxfp4_fouroversix/run_qwen3_30b_a3b_fsdp2.sh
~~~

Repeat with fresh RUN_ROOT for standard/mae and paired seeds.
The script inherits rollout QAT from actor QAT, exports the correct source paths
to Ray workers, records resolved config/two-repo SHAs/import paths, checks the
frozen parquet hashes, and requires resume disabled. Defaults are eager rollout,
8 NPUs and 3 functional updates. Start with functional checks; only then consider
the planned 12-step pilot and 30-step multi-seed validation.
Reward from 2-3 updates does not select the winning metric.
