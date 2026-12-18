<h1 align="center">SkyAudio-V1: Full-Scene Audio Understanding,<br>Generation, and Editing</h1>

<p align="center">
  🎧 <a href="https://platform.mureka.ai/skyaudio">SkyAudio API (EN)</a> ·
  🎧 <a href="https://platform.mureka.cn/skyaudio">SkyAudio API (CN)</a> ·
  🔊 <a href="https://rg975ojk5z.feishu.cn/wiki/Scg1wtJfEi0nyakChGZcHER4nNe">Demo Gallery</a> ·
  📄 <a href="https://arxiv.org/pdf/2612.11830">Paper</a> ·
  🤗 <a href="https://huggingface.co/datasets/Skywork/SkyAudio-EditBench">Hugging Face Dataset</a>
</p>

https://github.com/user-attachments/assets/524d59ac-18c7-47d0-b59d-b0618b28392f

## 📰 News

- **Dec 9, 2026** · 🚀 Introducing **SkyAudio-V1** for full-scene audio understanding, generation, and editing, alongside [SkyAudio-EditBench](#skyaudio-editbench).

## Introduction

👋 Welcome to **SkyAudio-V1**! We built this audio foundation model for **understanding, generating, and editing** speech, music, environmental sounds, and their mixtures. It uses a continuous audio tokenizer and a Transfusion-based Mixture-of-Transformers backbone across all three capabilities.

- 🎧 **Understand** speech, instruments, and sound events in the same recording. The model can transcribe dialogue or lyrics and answer questions about what it hears.
- 🎵 **Generate** **3 seconds to 5 minutes of audio** from a text prompt. Speech generation covers **over 400 languages and 26 Chinese dialects**.
- 🎚️ **Edit** recordings with **more than 70 types of edits**. For example, ask SkyAudio-V1 to replace a line of dialogue while preserving the speaker’s voice and the music behind it.

![SkyAudio-V1 architecture and attention patterns for audio understanding, generation, and editing](assets/intro.jpeg)

We also introduce [SkyAudio-EditBench](#skyaudio-editbench) to evaluate whether an editor makes the requested change and preserves the surrounding audio.

## Installation

SkyAudio-V1 runs through a hosted API, so inference requires no local installation. For SkyAudio-EditBench, follow the setup steps under [SkyAudio-EditBench Evaluation](#skyaudio-editbench-evaluation).

## Inference

Use the SkyAudio-V1 API to generate speech and sound or edit an existing recording. Choose the API portal you prefer, either [SkyAudio API (EN)](https://platform.mureka.ai/skyaudio) or [SkyAudio API (CN)](https://platform.mureka.cn/skyaudio). Create an API key there and follow the example for your task. Use the returned task ID to check its status and download the audio when it is ready. When editing your own test audio, set `prompt_optimizer` to `true` to enable prompt enhancement, and set it to `false` for SkyAudio-EditBench to use the benchmark instructions as written.

## Evaluation

### Evaluate Audio Editing

#### SkyAudio-EditBench

We introduce **SkyAudio-EditBench**, a benchmark for instruction-guided editing of speech, music, environmental sounds, and their mixtures. It contains **2,220 requests across 74 tasks**, with 30 requests per task. Each request gives the editor one source recording and a text instruction in English or Chinese. An instruction can apply to the whole recording, a particular speaker or sound, or a specified time interval. A target recording is provided for evaluation.

The taxonomy describes each task from two perspectives. **Five edit targets** identify what changes in the recording. They cover signal, entity, attribute, content, and structure. For example, adjusting a voice’s volume changes the signal level, replacing a spoken phrase changes its content, and changing the tempo of a piece of music changes its temporal structure. **Eight task families** group tasks by the skills an editor needs to make those changes.

The preview includes a request to remove crowd noise while preserving the dialogue and other sound effects. Listen to the source and target together to hear what the editor is asked to change. [▶️ Listen to the examples](https://huggingface.co/datasets/Skywork/SkyAudio-EditBench/viewer/mini/test)

![Five edit targets in SkyAudio-EditBench](assets/edit-targets.svg)

[![Eight task families and their 74 tasks. Select to enlarge.](assets/task-families.png)](assets/task-families.svg)

#### SkyAudio-EditBench Evaluation

**Omni scoring covers all 2,220 requests.** The judge listens for the requested change and checks whether the edit preserves the surrounding audio. Current audio models can struggle to interpret certain changes in a recording, which can introduce errors into their judgments. To reduce the impact of these limitations, we complement the listening assessment with **quantitative measurements for 1,306 annotated requests across 45 tasks**.

##### Prepare the editing requests

From the repository root, enter the evaluation folder. Run the remaining commands here. All `work/` paths below are relative to the repository root.

```bash
cd evaluation
```

First, install the dataset tools. This also creates `work/evaluation.env` for local settings.

```bash
bash setup.sh data
```

Run the command below to download the [public dataset](https://huggingface.co/datasets/Skywork/SkyAudio-EditBench) and prepare the input audio and editing instructions. If you already have a local copy, set `DATASET_DIR` in `work/evaluation.env` to its absolute path before running the command.

```bash
bash prepare.sh
```

The script prints the paths to two request lists. To run both evaluations, generate the 2,220 edits in `omni.jsonl` once. Both evaluators use the same outputs. If you only want quantitative metrics, generate the 1,306 edits in `metrics.jsonl`.

##### Generate and save the edited audio

Use the API portal you prefer ([SkyAudio API (EN)](https://platform.mureka.ai/skyaudio) or [SkyAudio API (CN)](https://platform.mureka.cn/skyaudio)) to submit each request with its `edit_caption` and source recording (`inputs[0].path`). The `<|audio:1|>` marker refers to that recording. Supply a source audio URL the API can read.

If the API rejects an audio submission, try converting the source to a 48 kHz stereo WAV file with 32-bit floating-point PCM and resubmitting it. For mono input, copy the samples to both channels at the original level.

**Target duration.** For each SkyAudio-EditBench request, pass `target_duration` to the SkyAudio API as `duration` and set `prompt_optimizer=false`. Use the value as provided, in seconds to two decimal places. It gives the duration of the target recording, including when an edit changes the length. Inference requires only the source recording, the editing instruction, and this duration. Reserve the target recording for evaluation.

```python
payload["duration"] = request["target_duration"]
payload["prompt_optimizer"] = False
```

Download each result and save it as a WAV file in **`work/predictions/submission/`** using the request’s exact **`output_file`**. For example, if `output_file` is `8.wav`, save the edit as `work/predictions/submission/8.wav`, even when scoring a subset. Convert the download to WAV if needed.

Once the recordings are in place, run Omni scoring, quantitative metrics, or both using the commands below. Both evaluators read the same folder. If your outputs are already saved elsewhere with the expected filenames, set `PREDICTIONS_DIR` in `work/evaluation.env` to that folder’s absolute path.

##### Omni scoring

On first use, install the judge runtime and download [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) to `work/models/Qwen3-Omni-30B-A3B-Instruct/`.

```bash
bash setup.sh omni
```

Score the **2,220 requests across 74 tasks**. This command loads the judge directly on one GPU with enough memory for the model and its inference cache. To choose a device, set `CUDA_VISIBLE_DEVICES` before launching the command.

```bash
bash run_omni.sh
```

Open `tables/by_model.csv` at the printed path for the overall pass rate, `by_task.csv` for the breakdown, or `per_sample.csv` for individual decisions. An edit passes when instruction following and preservation both reach 4/5. Missing outputs count as failures.

##### Quantitative metrics

Of the 74 editing tasks in the comparison, **45 have annotations for quantitative scoring**. The [metric-to-task list](evaluation/editbench/quantitative-metrics.md) shows which tasks use each of the 17 metrics and how many requests contribute to each pairing.

For transcript comparisons, install [ICU4C 75](https://icu.unicode.org/download/75). If it is outside your system library path, set `ICU_I18N_LIBRARY` in `work/evaluation.env` to the absolute path of its i18n shared library.

Transcription uses a BF16-capable GPU. Run setup to install the evaluator and download [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) for transcription and [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) for word timing into `work/models/`, each in a folder named after the model.

```bash
bash setup.sh metrics
```

**Compute quantitative metrics for the 1,306 requests across 45 annotated tasks.** The script uses the same prediction folder and picks the applicable measurements for each request.

```bash
bash run_metrics.sh
```

Open `tables/summary.csv` at the printed path. For each metric, `value_with_coverage` shows the value followed by the number of successfully scored requests over the number eligible for that metric, for example `0.18 (27/30)`. If none could be scored, the cell reads `N/A (0/30)`. The numeric `value`, `scored`, and `eligible` columns are available separately. Open `scores.csv` for individual measurements and skip reasons.

#### SkyAudio-EditBench Evaluation Results

![SkyAudio-EditBench heatmaps comparing nine models across five edit targets](assets/editbench-results-by-target.png)

![SkyAudio-EditBench heatmaps comparing the same nine models across eight task families](assets/editbench-results-by-family.png)

## Citation

```bibtex
@misc{chen2026skyaudiov1fullsceneaudiounderstanding,
      title={SkyAudio-V1: Full-Scene Audio Understanding, Generation, and Editing},
      author={Guibin Chen and Xiaoguang Xuan and Hongwen Sun and Chengfang Luo and Zheng Chen and Baoxuan Gu and Zhengcong Fei and Hao Zhang and Yiyong Xiao and Jiacheng Xu and Sheng Chen and Chaojie Wang and Dongai Liu and Zhiheng Xu and Yuzhe Jin and Yao Peng and Jiangping Yang and Xinghui Li and Mingshan Chang and Yiming Wang and Xiansong Lai and Shiwen Tu and Tuanhui Li and Jingchen Wu and Fenghao Zhu and Peiqi Jiao and Youqiang Zhang and Peng Zhao and Chaofeng Ao and Yuhao Feng and Max W. Y. Lam and Chien-Hung Liu and Qisheng Lin and Shuai Yuan and Minwei Gu and Yahui Zhou},
      year={2026},
      eprint={2612.11830},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2612.11830},
}
```
