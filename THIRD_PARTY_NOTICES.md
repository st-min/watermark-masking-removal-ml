# Third-Party Notices & Attributions

This repository includes and references third-party open-source software, academic works, and public datasets:

1. **Watermark-Removal-Pytorch (`third_party/watermark_removal_pytorch/`)**
   - Author: Rishik Mourya (`braindotai/Watermark-Removal-Pytorch`)
   - License: MIT License (full license text preserved in `third_party/watermark_removal_pytorch/LICENSE`)
   - Usage: Core Deep Image Prior (`SkipEncoderDecoder`, `DepthwiseSeperableConv2d`, optimization loop) used as the Stage 2 inpainting backbone.

2. **Deep Image Prior (Academic Reference)**
   - Ulyanov, D., Vedaldi, A., & Lempitsky, V. (2018). *Deep Image Prior*. IEEE/CVF CVPR 2018, pp. 9446–9454.
   - Reference URL: https://dmitryulyanov.github.io/deep_image_prior

3. **COCO 2017 Dataset (`unlabeled2017` — Excluded from Git; 6 lightweight demo images in `data/samples/`)**
   - Source: Common Objects in Context (COCO) — https://cocodataset.org
   - Image licensing follows the respective Flickr Creative Commons terms documented by COCO. Full dataset (~19 GB) is excluded via `.gitignore`; only 6 small demo images are bundled for quick-start verification.

4. **Prior Exploratory References (Not bundled in this repository)**
   - `CV_cnn-watermark` (Fully convolutional watermark removal attack) — noted Deep Image Prior as stronger generalization baseline.
   - `SWCNN` (IEEE TCSVT watermark removal reference) & PASCAL VOC 2012 devkit — consulted during literature review only.
