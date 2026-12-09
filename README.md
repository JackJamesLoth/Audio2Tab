<div align="center">

# Audio2Tab: End-to-End Automatic Guitar Tablature Transcription

<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
[![Paper](http://img.shields.io/badge/paper-arxiv.1111.11111-111111.svg)](https://arxiv.org/)
[![Conference](http://img.shields.io/badge/ISMIR-2026-4b44ce.svg)]([https://cmmr2025.prism.cnrs.fr/](https://ismir2026.ismir.net/))

</div>

## Description

Given an audio file of up to 30 seconds, Audio2Tab transcribes the audio and outputs a .gp5 file containing a tablature transcription, which can then be opened using common guitar tablature software such as [Guitar Pro](https://www.guitar-pro.com/) and [TuxGuitar](https://www.tuxguitar.app/).

## Installation

This repo is currently a work in progress and will be updated soon with a `requirements.txt` to help properly setup an environment.

## Data Preparation

We use a CSV file to point to the correct audio and tablature paths. Please reference the example CSV files in \[TO BE ADDED LATER\].

## Training

Use the following command to begin training:

```
python src/train.py \
  --manifest_csv DATA_CSV.csv \
  --token_list_path notebooks/all_tokens_dadagp_normalized_goattokens.json \
  --output_dir OUTPUT_DIR \
  --model_name_or_path openai/whisper-small \
  --num_train_epochs 4
```

To fine-tune an existing model, simply point `model_name_or_path` to a pretrained checkpoint.

There are also a large number of optional flags that can be used to control training. Please check `src/train.py` for a full list of training flags and default values (better documentation coming soon!).

## Evaluation

The `src/eval.py` script allows you to evaluate model checkpoints on test splits specified in the dataset CSV. As an example:

```
python src/eval.py \
  --manifest_csvs goat.csv synthtab.csv \
  --manifest_names goat synthtab \
  --checkpoint_paths GOAT_CHECKPOINT1 GOAT_CHECKPOINT2 \
  --checkpoint_names goat_1 goat_2 \
  --output_csv PATH/OUTPUT_FILE.csv \
  --tokenizer_dirs  TOKENSIZER_DIR TOKENSIZER_DIR \
  --feature_extractor_dirs FEATURE_EXTRACTOR_DIR \
  --per_device_eval_batch_size 32 \
  --dataloader_num_workers 4 \
  --device cuda \
  --skip_failed_aligned_examples
```

This will evalutate two different trained models on the test splits of both GOAT and SynthTab as defined by the CSV files. It will also skip any audio chunks in which the alignment fails.

### Full-song evaluation

`--methods` selects how each checkpoint is evaluated; every method adds its own row (see the `method` column) to the output CSV:

- `chunks` (default): per-chunk evaluation on chunks aligned to the annotation's note onsets.
- `naive`: full-song transcription matching the `naive` method of guitar-tablature-transcription. Each song is cut into consecutive non-overlapping windows from the start of the audio (`--full_song_window_seconds`, default `--max_audio_seconds`), every window is decoded with the annotated tempo forced as `tempo:<bpm> start`, cut to exactly its own length, and the pieces are stitched and scored once per song against the whole annotation.
- `naive_pred`: as `naive`, but the forced tempo is the median of the model's own per-window tempo predictions, the counterpart of guitar-tablature-transcription's `naive_bt`. Its `tempo_acc1`/`tempo_acc2` measure how well the model recovers the tempo.

Every method is scored with the measure layer removed (a note tied across a barline counts once), as guitar-tablature-transcription does. `--disable_aligned_metrics` skips the parangonar aligned-note metrics.

```
python src/eval.py \
  --manifest_csvs goat.csv \
  --manifest_names goat \
  --checkpoint_paths GOAT_CHECKPOINT \
  --output_csv PATH/OUTPUT_FILE.csv \
  --methods chunks naive naive_pred \
  --disable_aligned_metrics \
  --device cuda
```

## Interence

Use the following code to transcribe a specific audio file:

```
src/python infer.py \
  --checkpoint_path CHECKPOINT_DIR \
  --audio_path example_audio.wav \
  --output_dir OUTPUT_DIR \
  --tokenizer_dir TOKENIZER_DIR \
  --feature_extractor_dir FEATURE_EXTRACTOR_DIR
```

Currently the model is limited to up to 30 seconds of audio. We hope to expand on this sometime in the future.

## Checkpoints

We plan on hosting our best checkpoint here once this repo is public. 
