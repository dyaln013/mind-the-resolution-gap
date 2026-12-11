# Mind the Resolution Gap

**Transferring Satellite Road Models to Rural Drone Imagery**

Dylan Augustine Prabhu, SRM Institute of Science and Technology, Ramapuram

This project studies whether a road model trained on satellite imagery can be used to identify rural roads captured by drones. There hence are two viable paths, being:

1. Fine-tune the satellite-scale model on drone imagery. The intuition is to learn the "characteristics" of a road first, then fine-tune at the sharper scale.
2. Scale the drone imagery itself down to satellite scale.

This had its genesis as my Machine Learning course project. The initial version was not meant to research anything: I simply (and naively) took a model trained on DeepGlobe data and applied it to drone imagery. This is, understandably, poor.

My initial methodology was to fine-tune the model. However, post annotation, these models were underwhelming, and they forgot most of what they knew about satellite imagery. I concluded the project was a dead end, until I realised the simpler path of rescaling the drone imagery was untreaded.

After this realisation, the final model, despite never having seen drone imagery, performed comparably to the fine-tuned models.

This implies that much of the gap between satellite and drone imagery is a matter of scale, not of what a road looks like. That matters because labelled drone data is scarce and slow to produce: existing satellite models can be reused as they are, and their predictions can serve as draft labels for building drone road datasets.

## Results

Scored on native-resolution labels of held-out continents: 70 hand-labelled drone patches from 11 countries, leave-one-continent-out, 3 seeds.

| Exp. | Model | Predicts at | IoU | Precision | Recall |
|------|-------|-------------|-----|-----------|--------|
| a | Satellite C, zero-shot | native | 0.095 | 0.586 | 0.125 |
| d | Satellite C, zero-shot | 0.3 m | 0.391 | 0.765 | 0.494 |
| d | Satellite C, zero-shot | 0.5 m | 0.424 | 0.737 | 0.558 |
| d | Satellite C, zero-shot | 0.8 m | 0.437 | 0.701 | 0.593 |
| b | Satellite C, fine-tuned | native | 0.376 ± 0.006 | 0.597 | 0.536 |
| b | Satellite C, fine-tuned | 0.3 m | 0.500 ± 0.010 | 0.664 | 0.716 |
| c | ImageNet, fine-tuned | native | 0.419 ± 0.008 | 0.635 | 0.599 |
| c | ImageNet, fine-tuned | 0.3 m | 0.518 ± 0.007 | 0.720 | 0.699 |

- Rescaling to 0.8 m takes the zero-shot satellite model from 0.10 to 0.44 IoU with no drone labels.
- Fine-tuned models also do better on downsampled imagery (0.50 to 0.52 at 0.3 m).
- After fine-tuning, satellite pretraining is no better than ImageNet initialisation.
- Fine-tuning on drone imagery alone halves accuracy on the satellite test split (0.418 to 0.203).

## Requirements

The notebook is written for Google Colab with a GPU. It installs its own packages (`segmentation-models-pytorch`, `tabulate`, `scikit-image`).

You need:

- a Drive folder for checkpoints and results (`DRIVE_ROOT`, default `MyDrive/rural-mapper-v2`)
- Kaggle credentials: `kaggle.json` in `DRIVE_ROOT`, or Colab secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`
- WHU-RuR+ train and test splits as Kaggle datasets (`KAGGLE_WHU`, `KAGGLE_WHU_TEST`)
- the drone set zip (`uav_road_set_*.zip`) in `DRIVE_ROOT`

DeepGlobe is downloaded from its public Kaggle dataset. The drone set is not in this repo.

## Usage

Open `mind_the_gap_pipeline.ipynb` in Colab, edit the config cell (cell 2) and run all cells. `STAGES` switches each stage on or off:

| Stage | What it does |
|-------|--------------|
| `satellite_train` | trains the three satellite recipes A, B and C |
| `satellite_eval` | scores them on the official WHU-RuR+ test split, with a nine-scale sweep |
| `drone` | runs experiments a / b / c / d and the learning curve |
| `forgetting` | scores the fine-tuned models back on the satellite test split |
| `outputs` | writes tables, figures and `summary.md` |

Each stage skips work that is already saved, so the notebook can be rerun after a disconnect. Set `SMOKE = True` for a quick end-to-end check.

## Method

- **Model:** U-Net with a ResNet-34 encoder, trained with BCE + Dice loss.
- **Satellite recipes:** A is WHU-RuR+ with narrow scale augmentation, B uses wide scale augmentation (0.25x to 4x), C adds DeepGlobe to B.
- **Drone experiments:** (a) C zero-shot at native resolution, (d) C zero-shot on rescaled imagery, (b) C fine-tuned on drone patches, (c) ImageNet model fine-tuned the same way.

## Acknowledgements

- WHU-RuR+, Wang et al., 2025
- DeepGlobe road extraction, Demir et al., 2018
- Drone imagery from OpenAerialMap contributors, under Creative Commons licences
- [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)

## Example

A held-out patch from Ukraine at 4.2 cm per pixel. Green is correct road, red is false road, blue is missed road. The satellite model misses the road at native resolution (a) and finds it once the patch is rescaled to 0.8 m (d).

![Predictions on a held-out Ukraine patch](assets/example_ukraine.png)
