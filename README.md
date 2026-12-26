# Low-bit quantization of a small language model

![Overview](docs/overview.png)

How far can the numbers inside a language model be pushed down to 4 bits before the model stops working, and which tricks help? This repository studies that question on `facebook/opt-125m`, using simulated ("fake") quantization written from scratch in PyTorch.

It is a learning and measurement project. Every method is a few lines in one notebook, so each step can be read, changed and re-run.

[Open the notebook in Colab](https://colab.research.google.com/github/HanksR/low-bit-llm-quantization/blob/main/notebooks/01_low_bit_quantization_opt125m.ipynb)

## What is measured

Perplexity (lower is better) on two kinds of text:

- **WikiText-2**, test split, the usual benchmark.
- **Geophysics abstracts** from arXiv (`physics.geo-ph`), a second domain that I added.

Settings follow the usual notation: `W4A16` means 4-bit weights and 16-bit activations, `g128` means one scale per 128 weights.

## Results

First full run, seed 0, on an RTX 5060 laptop GPU. Full context length of 2048 tokens, whole WikiText-2 test set.

| Setting | WikiText-2 | Geophysics | Bits per weight |
|---|---:|---:|---:|
| FP16 reference | 27.66 | 50.39 | 16 |
| W8A16, per channel | 27.66 | 50.50 | 8 |
| W4A16, per channel | 37.29 | 67.62 | 4 |
| W4A16, g128 | 30.48 | 55.56 | 4.25 |
| W3A16, g128 | 51.23 | 88.29 | 3.25 |
| W4A16, g128, AWQ style search | 29.48 | 53.71 | 4.25 |
| W8A8 | 27.83 | 50.57 | 8 |
| W4A8, g128 | 30.30 | 54.94 | 4.25 |
| W4A4, g128, plain rounding | 4834.75 | 6870.15 | 4.25 |
| W4A4, g128, smoothing (alpha 0.8) | 41.05 | 71.26 | 4.25 |
| W4A4, g128, 1% of channels in FP16 | 32.00 | 57.96 | 4.37 |
| W4A4, g128, smoothing and 1% in FP16 | 31.51 | 56.67 | 4.37 |
| W4A4, g128, smoothing and 2% in FP16 | 31.14 | 56.04 | 4.49 |

The full table is in `results/results_main.csv`.

![Perplexity by method](results/fig_ppl_by_method.png)

What the numbers say:

1. **Weights alone are the easy part.** 4-bit weights with groups of 128 cost about 2.8 perplexity points over FP16 on WikiText-2. Groups matter: without them the cost is 9.6 points.
2. **Quantizing activations is where it breaks.** Plain W4A4 gives a perplexity of 4,835, so the model is useless. A few activation channels are far larger than the rest, they set the step size, and every other channel collapses onto one or two levels.
3. **Two fixes recover most of it.** Keeping the largest 1% of channels in FP16 brings W4A4 down to 32.0. Adding SmoothQuant style smoothing, with alpha picked on a validation split, brings it to 31.5. Smoothing alone is not enough (41.0 at the best alpha).
4. **AWQ style scale search helps weight-only quantization a little.** It recovers about one of the 2.8 points lost by plain rounding at W4A16 g128.

Memory for the quantized linear layers drops from 170 MB to 45 MB at 4.25 bits. The embedding tables (80 MB) stay in FP16, so the whole model goes from 250 MB to 126 MB, not to a quarter.

## Own question: does the calibration text matter?

SmoothQuant and AWQ look at real activations to choose their scales. I wanted to know whether scales fitted on general text hold up on a different domain, so the notebook calibrates on WikiText-2 or on geophysics abstracts and evaluates on both.

| Method | Calibrated on | WikiText-2 | Geophysics |
|---|---|---:|---:|
| W4A16 g128, AWQ style | WikiText-2 | 29.48 | 53.71 |
| W4A16 g128, AWQ style | geophysics | 29.94 | 53.31 |
| W4A4 g128, smoothing and 1% FP16 | WikiText-2 | 31.51 | 56.67 |
| W4A4 g128, smoothing and 1% FP16 | geophysics | 31.28 | 56.74 |
| W4A16 g128, plain rounding (no calibration) | none | 30.48 | 55.56 |

The AWQ rows hint that matching the calibration domain helps a little (53.31 against 53.71 on geophysics), but the W4A4 rows show no such pattern, and the differences are under half a point. With one seed and a model this small, I would not call this an effect. A fair next step is several seeds and a larger model.

## Run it

**Google Colab.** Open the notebook, choose `Runtime > Change runtime type > T4 GPU`, then `Runtime > Run all`. Set `QUICK = True` in the config cell for a short smoke test with rough numbers. The full run took about 10 minutes on the laptop GPU above. I have not timed it on a T4 yet.

**Locally.** Python 3.10 or newer and a CUDA GPU with about 4 GB free:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # match your CUDA version
pip install -r requirements.txt
jupyter lab notebooks/01_low_bit_quantization_opt125m.ipynb
```

The notebook saves tables and figures to `results/` (or to Google Drive when it is mounted in Colab).

## Limitations

- Quantization is simulated. Nothing here measures speed, memory traffic or energy.
- Only the inputs of the six linear layers in each block are quantized. Attention scores and the KV cache stay in FP16, so the W4A4 setting is easier than a complete pipeline.
- One small model and one seed. OPT-125m has milder activation outliers than the multi-billion-parameter models these methods were designed for.
- The methods are simplified versions of the published ones, for example there is no weight clipping search in the AWQ part. The notebook states each simplification where it is made.
- The two figures in `results/` were redrawn in grey from the numbers of that first run. Re-running the notebook rewrites all figures.

## References

- Zhang et al., *OPT: Open Pre-trained Transformer Language Models*, arXiv:2205.01068
- Dettmers et al., *LLM.int8()*, arXiv:2208.07339
- Xiao et al., *SmoothQuant*, arXiv:2211.10438
- Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*, arXiv:2306.00978
- MIT 6.5940, *TinyML and Efficient Deep Learning Computing*, whose lab topics inspired the exercise. This project is not affiliated with the course.

## Layout

```
notebooks/   the study, one self-contained notebook
results/     tables and figures from the first full run
docs/        the overview image
```

## License

MIT, see `LICENSE`.
