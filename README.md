# Emulating CO Line Radiative Transfer Euqation with Deep Learning

COEmuNet is a PyTorch implementation of a deep-learning surrogate for CO line radiative transfer in the atmospheres of AGB stars. An asymmetric 3D residual autoencoder maps three physical fields—line-of-sight velocity, temperature, and number density—to synthetic intensity images. The associated paper is published at [RAS Techniques and Instruments](https://academic.oup.com/rasti/article/doi/10.1093/rasti/rzaf028/8211810).

<p align="center">
  <img src="./assets/resnet.png" alt="Architecture of the asymmetric 3D residual autoencoder" width="900" />
</p>
<p align="center">
  <img src="./assets/mulfreq1.png" alt="Example multi-frequency synthetic observations" width="460" />
</p>


## Models and datasets

| Dataset | Observation setup | Model selected by training | Configuration |
|---|---|---|---|
| `faceon` | Single frequency, fixed viewing direction | `Net` | [faceon_dataset.yaml](./config/faceon_dataset.yaml) |
| `rotation` | Single frequency, rotated viewing directions | `Net` | [rotation_dataset.yaml](./config/rotation_dataset.yaml) |
| `mulfreq` | Multiple frequencies, rotated viewing directions | `Net3D`, instantiated with seven frequencies | [mulfreq_dataset.yaml](./config/mulfreq_dataset.yaml) |

The models use separate 3D encoders for the three input fields, combine their representations in a latent space, and decode intensity images. Model definitions are in [ResNet3DModel.py](./utils/ResNet3DModel.py). The grid-size options are `32`, `64`, and `128`; supplied configurations use `64`.

The original project documentation credits Jan Bolte for hydrodynamical models generated with [AMRVAC](https://amrvac.org/), and [Pomme](https://github.com/Magritte-code/pomme) for forward line formation. The underlying simulation dataset is not bundled; the original documentation states it is available on reasonable request to the corresponding author.

## Installation

Run commands from the repository root in an isolated Python environment:

```bash
git clone https://github.com/beaversliv/COEmuNet.git
cd COEmuNet
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
python -m pip install torchmetrics
```

The dependency file is named [requirement.txt](./requirement.txt), singular. It pins PyTorch to `2.4.0` and includes packages for data generation as well as training. `torchmetrics` is imported by the loss module but is missing from that file; its version is not pinned here. MPI-dependent data preparation also requires an MPI runtime.

Single-process training selects CUDA when available and otherwise CPU. Distributed training uses CUDA/NCCL and expects a Slurm environment.

## Prepare training data

Training reads newline-separated HDF5 file paths from the corresponding [dataset directory](./dataset/data):

- `dataset/data/<dataset_name>/train.txt`
- `dataset/data/<dataset_name>/test.txt`

Replace the supplied paths with paths to your local data. Relative paths are resolved from the working directory. The `test.txt` split is evaluated every epoch and used to select the best checkpoint; reserve a separate held-out split if you need an independent final evaluation.

Update `dataset.statistics.path` in the selected YAML configuration to point to statistics computed for your training data. The statistics groups used by the code are:

| Group | Required values |
|---|---|
| `velocity` | `mean`, `std` |
| `temperature` | `min`, `median` |
| `density` | `min`, `median` |
| `intensity` | `min`, `median` for single frequency; `min`, `max` for multiple frequencies |

The current [training loader](./utils/dataloader.py) reads `coemunet_input` and `output` from each HDF5 chunk. The [preprocessing chunk writer](./dataset/preprocess/train_test_split.py) writes `input` and `output` instead. Align this schema and the output shapes before training; the loader does not normalize raw physical fields on the fly.

## Training

After correcting the data/configuration issues listed below, a single-process invocation is:

```bash
python main.py \
  --config config/faceon_dataset.yaml \
  --ddp_on false \
  --use_checkpoint false \
  --use_scheduler false \
  --batch_size 128 \
  --epochs 500 \
  --lr 0.0004 \
  --alpha 0.8 \
  --save_path results/faceon
```

Use the rotation or multi-frequency configuration for the corresponding dataset. Command-line overrides are merged with YAML settings by [config.py](./utils/config.py).

| Option | Purpose |
|---|---|
| `--config` | YAML configuration path |
| `--grid` | Model grid size: `32`, `64`, or `128` |
| `--batch_size` | Overrides `dataset.batch_size`, the loader's chunk mini-batch size |
| `--seed`, `--epochs`, `--lr` | Random seed, epoch count, and Adam learning rate |
| `--alpha` | MSE weight; the Fourier loss receives weight `1 - alpha` |
| `--save_path`, `--log_file`, `--model_file` | Output directory and filenames |
| `--use_checkpoint`, `--resume_checkpoint`, `--stage` | Checkpoint loading controls |
| `--ddp_on` | Enable distributed training |

There is no `--beta` command-line option. Scheduler options exist, but scheduler initialization currently needs repair; the example explicitly disables it.

### Distributed execution

The distributed branch reads `SLURM_NTASKS`, `SLURM_PROCID`, and `SLURM_LOCALID`. Set a shared `MASTER_ADDR` and `MASTER_PORT` for all processes and launch one process per GPU through your Slurm job. `SLURM_CPUS_PER_TASK` controls the data-loader worker count.

Within a suitably configured GPU allocation, the command takes this form:

```bash
srun python main.py \
  --config config/faceon_dataset.yaml \
  --ddp_on true \
  --use_scheduler false \
  --save_path results/faceon_ddp
```

Setting `--ddp_on true` alone does not launch worker processes. The current entry point reads Slurm rank variables rather than the rank variables supplied by a plain `torchrun` invocation.

## Loss and evaluation metrics

[loss.py](./utils/loss.py) implements the training objective and image metrics. The trainer sums the two values returned by `FreqMse`, giving:

```text
loss = alpha * MSE(prediction, target)
     + (1 - alpha) * mean(abs(FFT2(target) - FFT2(prediction)))
```

`FFT2` operates over the last two spatial dimensions. This objective is evaluated on the preprocessed tensors. With `alpha = 0.8`, MSE receives weight `0.8` and the Fourier-domain term receives weight `0.2`.

The evaluation metrics are:

- **MaxRel:** postprocesses predictions and targets back to intensity space, divides absolute error by the target maximum across frequency channels at each pixel, averages over channels and pixels, and reports a percentage. The metric helper returns the median across samples in a batch.
- **ZNCC:** zero-mean normalized cross-correlation, averaged over samples and frequency channels.
- **SSIM:** structural similarity from TorchMetrics, evaluated per frequency channel and averaged.

ZNCC and SSIM operate on preprocessed tensors. See the distributed aggregation limitation below before interpreting multi-GPU metrics.

## Outputs and checkpoints

[Trainer](./utils/trainclass.py) writes to `output.save_path`:

- The configured log file, containing training and evaluation metrics.
- The configured model file, overwritten after each epoch.
- `best_sofar_<model_file>`, updated when the monitored MaxRel improves.

Checkpoints contain the epoch, model and optimizer state dictionaries, a scheduler-state field, and the current MaxRel. The current training loop does not automatically generate history plots or prediction pickle files, even though configuration fields for those outputs remain. It runs for the configured epoch count without early stopping.

To download the project's pretrained checkpoint:

```bash
bash download_checkpoints.sh
```

The [download script](./download_checkpoints.sh) installs `gdown` if needed and targets `checkpoint/pretrained.pth`. Availability and model compatibility must be checked before use.

Checkpoint loading is enabled with `--use_checkpoint true --resume_checkpoint <path> --stage 2`. Treat this as loading model/optimizer state: the current loop does not resume its epoch counter from the saved epoch, and scheduler-state restoration is inconsistent.

## Repository guide

| Path | Purpose |
|---|---|
| [main.py](./main.py) | Training entry point and CLI |
| [config/](./config/) | Dataset and training configurations |
| [utils/ResNet3DModel.py](./utils/ResNet3DModel.py) | Single- and multi-frequency neural networks |
| [utils/trainclass.py](./utils/trainclass.py) | Training, evaluation, logging, and checkpoint saving |
| [utils/loss.py](./utils/loss.py) | Fourier/MSE objective and evaluation metrics |
| [utils/dataloader.py](./utils/dataloader.py) | HDF5 datasets and repeated data loader |
| [utils/config.py](./utils/config.py) | YAML loading and CLI overrides |
| [utils/utils.py](./utils/utils.py) | Logging, checkpoint loading, and distributed setup |
| [dataset/data_gen/](./dataset/data_gen/) | Synthetic observation generation |
| [dataset/preprocess/](./dataset/preprocess/) | Outlier filtering, statistics, transforms, and chunking |
| [eval.py](./eval.py) | Evaluation and inference-timing utilities requiring adaptation |
