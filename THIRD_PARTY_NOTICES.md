# Third-party notices

The repository's MIT license covers the MOSAIBeads software. The palette data,
model, and sample images carry the terms described below.

## Palette data

The six bundled JSON files come from
[makebead/craft-color-codes at commit ad05b93987c6ecc249c2b7940d621923f06c7cad](https://github.com/makebead/craft-color-codes/tree/ad05b93987c6ecc249c2b7940d621923f06c7cad).
MakeBead's contributions are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The Perler, Hama, and Artkal data retain the original MIT notice from
maxcleme/beadcolors. See [palette sources](data/palettes/SOURCES.md) for the
file-by-file provenance, the license scope for the MARD compilations, and the
upstream MIT license text.

## Face detection model

`data/models/face_detection_yunet_2023mar.onnx` is the YuNet face detection model
from [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
The model is distributed under the [upstream MIT license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE).

## Benchmark samples

| File in `assets/samples/` | Source and credit | License |
| --- | --- | --- |
| `portrait_astronaut.png` | NASA portrait of Eileen Collins, via scikit-image's `data.astronaut()`. [NASA Great Images source](https://flic.kr/p/r9qvLn) | Public domain |
| `pet_chelsea.png` | *Chelsea the cat*, photograph by Stefan van der Walt, via scikit-image's `data.chelsea()`. [scikit-image data documentation](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), public domain dedication |
| `landscape_moraine.jpg` | Gorgo, *Moraine Lake 17092005*, via Wikimedia Commons (resized). [Source photograph](https://commons.wikimedia.org/wiki/File:Moraine_Lake_17092005.jpg) | Public domain, released by the photographer |
| `anime_wikipetan.png` | Wikipe-tan face, character artwork by Kasuga, via Wikimedia Commons. [Commons artwork collection](https://commons.wikimedia.org/wiki/Category:Wikipe-tan) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| `logo_tux.png` | Tux by Larry Ewing (lewing@isc.tamu.edu) and The GIMP, via Wikimedia Commons. [Commons source](https://commons.wikimedia.org/wiki/File:Tux.png) | Attribution. Credit Larry Ewing and The GIMP when using or modifying the image. |

The two grid parser fixtures in `assets/parser/` were generated for MOSAIBeads
with the built-in Codex image generation tool. They use original prompts and no
reference images. The prompt text and measured grid geometry are recorded in
[the Stage 3 benchmark](benchmarks/STAGE3.md).

The benchmark illustrations resize the credited images above, map pixels to bead
colors and annotate the results. The comparison plate containing Wikipe-tan is
available under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
The portable executable includes upstream Python, OpenCV, wheel and frontend
dependency notices. Its release also provides the notices as a separate ZIP.

## Optional vision scoring

- SqueezeNet-LPIPS uses Zhang et al.'s LPIPS implementation and bundled LPIPS
  calibration weights under its [BSD 2-Clause license](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE).
  The backbone checkpoint is the
  [TorchVision SqueezeNet 1.1 ImageNet weight](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.squeezenet1_1.html).
- DINOv2-small by Oquab et al. uses the
  [Apache 2.0 model release](https://huggingface.co/facebook/dinov2-small)
  and is loaded through Hugging Face Transformers.
- OpenCLIP is provided by the
  [MIT-licensed OpenCLIP project](https://github.com/mlfoundations/open_clip/blob/main/LICENSE).
  Compatible examples are the
  [LAION ViT-B/32 checkpoint](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)
  and the [MIT-licensed OpenAI CLIP ViT-B/32 checkpoint](https://github.com/openai/CLIP).

The optional model checkpoints are obtained separately and are not distributed
with this repository.

## Academic references

- Sharma, G., Wu, W., and Dalal, E. N. (2005). The CIEDE2000 color-difference
  formula: Implementation notes, supplementary test data, and mathematical
  observations. *Color Research & Application*, 30(1), 21–30.
  [DOI](https://doi.org/10.1002/col.20070)
- Weber et al. (2016). *Rapid, Detail-Preserving Image Downscaling* (DPID).
- Gerstner, T., DeCarlo, D., Alexa, M., Finkelstein, A., Gingold, Y., and
  Nealen, A. (2012). *Pixelated Image Abstraction*.
