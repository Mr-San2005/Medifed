# Quick comparison models

This folder contains two small centralized baselines to compare with MediFed:

- **Tiny CNN**: trained from scratch on 64x64 grayscale images.
- **Linear SVM**: a standardized `LinearSVC` trained on 32x32 grayscale pixel features.

Both use supervised learning on pooled training rows from the existing hospital manifests. The CNN uses Adam with cross-entropy loss. The SVM uses `LinearSVC` with `C=0.1`. By default, training is capped at 150 images per class (600 total for four classes), and the CNN runs for 3 epochs. These limits keep the run short; increase them only if you want to trade time for a stronger baseline. Results are evaluated on pooled validation rows and are not a separate test-set result.

From the repository root, with the project environment active:

```powershell
python comparison_model\train.py
```

To include an existing application checkpoint in the same comparison:

```powershell
python comparison_model\train.py --app-variant fedavg_global
```

The `--app-variant` value must match a checkpoint available to the app, such as `fedavg_global`, `fedbn_hospital1`, or `local_hospital1`. Hospital-specific variants are evaluated on that hospital's validation set; the global FedAvg variant uses the pooled validation sets.

## Recorded verification run

The following is one run with the default settings and the existing `fedavg_global` checkpoint. It used 600 training images, 753 pooled validation images, and the available CUDA GPU.

| Model | Validation accuracy | Macro F1 | Training time |
|---|---:|---:|---:|
| Tiny CNN (3 epochs) | 0.2297 | 0.2153 | 9.6 s |
| Linear SVM | 0.6494 | 0.6436 | 3.3 s |
| App FedAvg (`fedavg_global`) | 0.8579 | 0.8180 | Not applicable |

These are a quick-baseline verification, not a model-quality benchmark: the CNN's small size and short training budget intentionally prioritize speed. Times depend on the machine and device.

Optional runtime controls:

```powershell
python comparison_model\train.py --max-per-class 100 --epochs 2
```

Generated weights and reports are written under `comparison_model\output\`:

- `tiny_cnn.pt` and `linear_svm.joblib`
- `comparison_metrics.csv` with accuracy and macro precision/recall/F1
- `confusion_matrices.csv`

The app's original data, models, and results are not changed.
