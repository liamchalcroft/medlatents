# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-27

### Added

- `medlatents.phenotypes.pose`: slice direction, spacing and field of view from
  an affine (`grid_geometry`), the head's position and tilt inside the field of
  view from a label map (`fit_head_pose`, `pose_in_grid`), and the inverse, a
  voxel grid from a sampled pose (`affine_from_pose`).
- `medlatents.data.native`: training crops at native resolution, without
  resampling. A memory-mapped `VolumeIndex`, a resumable `CropSampler` that
  batches by crop shape, a `SliceSimulator` that turns thin-slice scans into
  relabelled thick-slice ones, and `NativeCropDataset`, whose crops carry their
  voxel-to-head affine and the metadata tensors `FlowSCM` uses.
- `FlowSCM.fit_support`: records which variables each data source ever
  observes. Sampling and imputation then leave the others missing instead of
  inventing values that their children never saw in training. Interventions can
  still set them.
- `medlatents.causal.refine_mechanisms`: a second training stage for `FlowSCM`
  that draws rare combinations of parents more often and fills the parents'
  gaps with draws from the model. It fixes guesses for parents that no source
  records together. `fill_gaps` imputes a whole training set in chunks.
- `FlowSCM.loss(names=)` and `FlowSCM.mechanism_parameters` train one mechanism
  alone.

### Fixed

- `FlowSCM` used one embedding for "not recorded" and for a parent hidden by
  parent dropout, so the children of an optional variable learned a blend of the
  two: sampled rows could have details of a disease that was not recorded. "Not
  recorded" now has its own embedding. Older checkpoints load and behave as
  before; retrain to benefit.
- `ConsistencyTrainer` and `SPOTrainer` left a `D3PM` on the CPU, so discrete
  training failed on a GPU unless it was built with `device=`. They now move it,
  as the other trainers do.

## [0.2.0] - 2026-12-13

### Added

- `medlatents.causal`: flow-based structural causal models over tabular
  variables (`CausalGraph`, `Variable`, `TabularCodec`, `FlowSCM`), with
  abduction, interventions, counterfactuals and imputation of missing
  variables. Categorical and binary-vector noise is abducted by rejection
  then elliptical slice sampling; two-class variables use a probit threshold
  mechanism with exact abduction. Variables can carry tiers and edges can be
  forbidden. Diagnostics: per-variable scores, HSIC noise-parent independence
  tests (`noise_dependence`) and composition / reversibility checks
  (`consistency`).
- `medlatents.phenotypes`: a PyTorch port of SynthSeg 2.0 (`SynthSeg`, robust
  and standard modes, parcellation, QC), volume markers, shape markers
  (mid-sagittal plane, midline shift, ventricle and lesion measures) and a
  tumour-label convention registry. No weights are shipped or downloaded:
  `convert_synthseg_weights` converts a local FreeSurfer install, whose licence
  applies (optional extra `phenotypes`, for h5py).
- `SEDD` (score entropy discrete diffusion, with absorbing and uniform graphs)
  and `MDLM`.
- The token dataset loader reads `.jvol` volumes.

### Changed

- Requires medrs 0.3 or later (`.jvol` format version 2) and medtokenizers
  0.2 or later.
- `SEDDLoss` and the old discrete-diffusion schedulers are deprecated in
  favour of `SEDD`.

### Fixed

- Discrete flow matching masks tokens independently (not one draw per
  sequence), and its Euler solver only resamples positions that are still
  masked.
- MaskGIT no longer passes the token mask as an attention mask (queries could
  only attend to masked positions); its loss and validation use masked
  positions only; inpainting is fixed.
- D3PM variational-bound weighting, the strided Gaussian posterior, the BFN
  accuracy schedule, REG schedules, the CFG call signature, and AR training
  without a BOS token.
- Training: EMA updates once per optimiser step, learning-rate units, resume,
  and no CUDA initialisation at import.
- Post-training: speculative decoding samples from the target distribution,
  DPO uses common random numbers, GRPO receives a gradient.
- The trainers no longer pass wandb's removed `Settings(start_method=...)`,
  which made tracker start-up fail with wandb 0.31.

Results in the NeurIPS 2026 paper were produced with 0.1.x and are unchanged.

## [0.1.2] - 2026-09-25

### Changed

- Requires medtokenizers 0.1.2 or later, which decodes VQ tokens with the
  same codebook normalisation as the forward pass. Earlier medtokenizers
  versions decode `use_norm=True` VQ tokens incorrectly through `detokenize`,
  which the evaluation utilities in this package use.

### Fixed

- `BayesianFlowTransformer.sample` masks the pad and mask tokens in log space
  before the softmax. Previously they were zeroed after it, so when the
  posterior concentrated on one of them (for example, from an untrained or
  weakly trained model over many steps) every remaining probability underflowed
  and `torch.multinomial` failed.

## [0.1.1] - 2026-09-25

### Changed

- The README now points to the paper's reproduction repository,
  [tokenizer-generator-coupling](https://github.com/liamchalcroft/tokenizer-generator-coupling),
  which holds the experiments, result files and figure scripts.
- The paper is linked from the README (arXiv badge), from `pyproject.toml`
  (`Paper` project URL), and from `CITATION.cff`, whose preferred citation is
  now the NeurIPS 2026 conference paper (arXiv:2608.07713). The README BibTeX
  entry is updated to match.
- `scripts/tokenize_medmnist.py` imports the installed `medtokenizers` package
  instead of prepending a sibling source checkout (located via
  `MRI_DISCRETE_ROOT` / `MEDTOKENIZERS_ROOT`) to `sys.path`.

## [0.1.0] - 2026-08-07

Initial public release, accompanying the paper "Tokenizer-Generator Coupling in
Medical Image Generation".

### Added

- Generative model families for discrete and continuous medical-image latents:
  autoregressive transformer, MaskGIT, D3PM and SEDD discrete diffusion,
  discrete and continuous flow matching (incl. Rectified Flow and RF++), and
  Bayesian Flow Networks.
- Advanced sampling: Halton scheduler, KLASS early stopping, time-dependent
  classifier-free guidance schedules, decoupled ST-Gumbel-Softmax, and
  speculative decoding.
- Post-training: DPO (autoregressive / discrete / flow / diffusion, plus SPO),
  RL (GRPO / DDPO / GARDO), distillation (reflow, consistency),
  preference / reward modeling, and self-play.
- Rasterization utilities (Hilbert, Z-order, S-curve, raster scan).
- Evaluation: FID with bootstrap confidence intervals, precision/recall,
  reconstruction metrics, memorization probes, classifier utility, and
  factorial analysis.
- Inference helpers: inpainting, super-resolution, KV-cache, and quantization.
- Interoperability with `medtokenizers` tokenizers and `medrs` medical-image
  I/O, so a tokenizer trained upstream can be paired with any generator here.
- `py.typed` marker so downstream type checkers consume the library's type
  hints.
- Sphinx documentation, a CPU-only quickstart, and
  `examples/end_to_end_pipeline.py`, which runs tokenizer pre-training,
  tokenization, generator training, sampling, and FID-192 in a single file.
- Continuous integration (GitHub Actions) with CPU lint, test, and docs lanes
  across Python 3.10-3.12 on Linux and macOS, plus a `.pre-commit-config.yaml`.
- Community health files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, `CITATION.cff`, and an MIT `LICENSE`.

### Security

- All `torch.load` call sites default to `weights_only=True`, so loading a
  checkpoint does not deserialize arbitrary pickled objects.

[Unreleased]: https://github.com/liamchalcroft/medlatents/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/liamchalcroft/medlatents/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/liamchalcroft/medlatents/releases/tag/v0.1.0
