# RefundAuditor

Code for **RefundAuditor: A Multi-Agent Framework for AI-Generated Refund Evidence Detection**.

RefundAuditor combines an AIGI artifact detector with three MLLM agents:
**Extractor** collects visual evidence and performs requested rechecks,
**Verifier** assesses authenticity and review support, and **Decider** produces
an `approve` or `deny` decision with a rationale.

## Setup

These instructions assume Linux/Bash and Python 3.10+. Run commands from the repository root and replace `/path/to/...` in the examples with your actual paths.

Before running, prepare:

- DDA COCO-SD-2 training pairs: [official training dataset](https://huggingface.co/datasets/Junwei-Xi/DDA-Training-Set).
- FraudBench evaluation data and review metadata: [official repository and resources](https://github.com/Tristan0318/FraudBench).
- Local DINOv3 ViT-H/16+ pretrained weights: [official model page](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m).
- Qwen API access on Alibaba Cloud DashScope: [get an API key](https://www.alibabacloud.com/help/en/model-studio/get-api-key). This repository defaults to `qwen3.7-plus`; support for image input and JSON responses is required.

Install PyTorch/torchvision for your GPU and Transformers with DINOv3 support:

```bash
python -m pip install -r expert_training/requirements.txt
python -m pip install -r requirements.txt
```

## 1. Train the artifact detector

```text
COCO-SD-2/
  0_real/000000000009.jpg
  1_fake/000000000009.png
  MSCOCO_train2017.json
```

```bash
python expert_training/train.py --data-root /path/to/COCO-SD-2 --model-path /path/to/dinov3-vith16plus-pretrain-lvd1689m --output expert_training/checkpoints --epochs 5
```

Training freezes the backbone and updates only LoRA and the classifier. See the
[training code](expert_training/train.py) for details.

The checkpoint is saved to
`expert_training/checkpoints/dinov3_vith16plus_dda/model_epoch_5.pth`.
Inference also requires the same pretrained backbone.

## 2. Start the expert service

In a separate terminal:

```bash
python serve_expert.py --model-path /path/to/dinov3-vith16plus-pretrain-lvd1689m --checkpoint expert_training/checkpoints/dinov3_vith16plus_dda/model_epoch_5.pth --device cuda:0 --port 8000
```

`GET http://127.0.0.1:8000/health` reports readiness; `POST /predict` returns
per-image risk scores. For authentication, set the same `AIGI_API_KEY` in
both the service and inference terminals.

## 3. Run the main experiment

### Prepare evaluation data

Preserve the FraudBench layout and review metadata:

```text
FraudBench/<category>/
  Negative/Review_<id>/<image>.jpg
  Negative/Review_<id>/MetaReview_<id>.json
  DeepFake/<generator>/Review_<id>/<image>.png
  DeepFake/Metadata/Edit_<id>.json
```

Genuine metadata uses `title` and `text` (or `content`). Synthetic metadata uses
`per_image` entries containing `image` and `reviewer_comment`.

### Set the API key

```bash
export MLLM_API_KEY="YOUR_API_KEY"
```

### Check inputs and the case manifest

The following command only plans cases and does not call model APIs:

```bash
python main_experiment.py --dataset-root /path/to/FraudBench --output runs/plan --scenario multi_with_review --require-paper-dataset --plan-only
```

`--require-paper-dataset` performs strict checks against the dataset size reported
in the paper: 29 categories, 2,932 cases and 6,940 images before scenario filtering.
It also checks the counts of genuine and synthetic samples and generator groups.
Omit this flag when checking a custom small dataset.

### Run inference and evaluation

After checking the case manifest produced by the planning command, run inference
in a separate output directory:

```bash
python main_experiment.py --dataset-root /path/to/FraudBench --output runs/main --scenario multi_with_review --api-model qwen3.7-plus --api-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 --api-key-env MLLM_API_KEY --expert-endpoint http://127.0.0.1:8000/predict --concurrency 20
python main_test.py --runs runs/main --scenario multi_with_review
```

Use the same `--scenario` value in both commands. Available settings are:

| Value | Experiment setting | Sample requirements |
| --- | --- | --- |
| `single_no_review` | Single image, without review text | One image |
| `single_with_review` | Single image, with review text | Matched text available |
| `multi_no_review` | Multiple images, without review text | At least two images per case |
| `multi_with_review` | Multiple images, with review text | At least two images per case and matched text |

In `multi_with_review`, all images in a case share the same review text.
The Verifier and Decider receive all nonempty comments in manifest order,
joined by spaces without image numbers. Exact duplicates after trimming
appear once. The manifest retains the original comments and records the
prompt version and review policy.

Runs save case manifests, per-case reports and summaries. Evaluation writes
`metrics.json` and `metrics.csv` using `mllm_decision`: `approve` for genuine
samples (`Negative`) and `deny` for generated evidence (`DeepFake`). Missing or
invalid predictions count as wrong.

## License

This project's code is released under the [MIT License](LICENSE).
