The [MIT licence](LICENSE) covers only this project's own code; everything in `public/explainers-data/` keeps its own licence.

# Third-party licences

A copy of the Apache 2.0 licence, for the parts that use it, is in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

This list names what is in each data folder, where it comes from and which licence we found. We looked at the sources on 29 December 2026. It is not legal advice.

## Not for commercial use, or with conditions

| What | Folder | What you must do |
|---|---|---|
| Weights of SQUIM Subjective | `squim-subjective` | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): no commercial use, name the source |
| MovieLens ratings and film titles | `dlrm` | [MovieLens terms](#movielens): no commercial use without permission, name the source, do not hint that the University of Minnesota or GroupLens supports you, pass on only under the same terms |
| Spoken digits | `wav2letter`, `deepspeech`, `conformer` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): name the source, share changes under the same licence |
| Photo "flower" | `alexnet`, `convnext`, `densenet`, `efficientnet`, `efficientnetv2`, `googlenet`, `inception-v3`, `maxvit`, `mnasnet`, `mobilenet-v2`, `mobilenet-v3`, `regnet`, `resnet`, `resnext`, `shufflenet-v2`, `squeezenet`, `swin`, `vgg`, `wide-resnet`, `faster-rcnn`, `fcos`, `retinanet`, `ssd`, `ssdlite`, `mask-rcnn`, `keypoint-rcnn`, `fcn`, `raft`, `quantization`, `yolo`, `clip`, `sam` | Name the author. The sources disagree on the licence, see [photos](#photos). To be safe, follow [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |
| Settings of Stable Diffusion | `stable-diffusion` | [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license): it has rules on use |
| Weights from torchvision, and some from torchaudio | see the table | No licence is stated for them. Check for yourself before you use them for anything else |

If you want to use this project commercially, take out at least `squim-subjective` and `dlrm`, with their covers, and check the weights marked "not confirmed".

## Every folder

"Values" are numbers recorded while a model ran. "Some weights" are a small chosen part of the weights of a model. "Found?" says if we found a statement in the source or on the official page.

| Folder | What is shipped | Where it comes from | Licence | Found? |
|---|---|---|---|---|
| `alexnet` | values, some weights; 5 photos | [AlexNet](https://docs.pytorch.org/vision/stable/models/alexnet.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `convnext` | values, some weights; 5 photos | [ConvNeXt Tiny](https://docs.pytorch.org/vision/stable/models/convnext.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `densenet` | values, some weights; 5 photos | [DenseNet-121](https://docs.pytorch.org/vision/stable/models/densenet.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `efficientnet` | values, some weights; 5 photos | [EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/efficientnet.html) from torchvision. Photos: cat, coffee, rocket, flower, temple. torchvision says the weights were ported from [pytorch-image-models](https://github.com/rwightman/pytorch-image-models/), a repository under Apache 2.0. | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `efficientnetv2` | values, some weights; 5 photos | [EfficientNetV2-S](https://docs.pytorch.org/vision/stable/models/efficientnetv2.html) from torchvision. Photos: cat, coffee, rocket, flower, temple. torchvision says the weights were ported from [google/automl](https://github.com/google/automl/tree/master/efficientnetv2), a repository under Apache 2.0. | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `googlenet` | values, some weights; 5 photos | [GoogLeNet](https://docs.pytorch.org/vision/stable/models/googlenet.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `inception-v3` | values, some weights; 5 photos | [Inception V3](https://docs.pytorch.org/vision/stable/models/inception.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `maxvit` | values, some weights; 5 photos | [MaxViT-T](https://docs.pytorch.org/vision/stable/models/maxvit.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `mnasnet` | values, some weights; 5 photos | [MNASNet 0.5](https://docs.pytorch.org/vision/stable/models/mnasnet.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `mobilenet-v2` | values, some weights; 5 photos | [MobileNet V2](https://docs.pytorch.org/vision/stable/models/mobilenetv2.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `mobilenet-v3` | values, some weights; 5 photos | [MobileNet V3 small](https://docs.pytorch.org/vision/stable/models/mobilenetv3.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `regnet` | values, some weights; 5 photos | [RegNetY-400MF](https://docs.pytorch.org/vision/stable/models/regnet.html) from torchvision. Photos: cat, coffee, rocket, flower, temple. These are not SWAG weights. The page only shows published facts (size, work, accuracy) of one SWAG model. | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `resnet` | values, some weights; 5 photos | [ResNet-50](https://docs.pytorch.org/vision/stable/models/resnet.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `resnext` | values, some weights; 5 photos | [ResNeXt-50 32x4d](https://docs.pytorch.org/vision/stable/models/resnext.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `shufflenet-v2` | values, some weights; 5 photos | [ShuffleNet V2 1.0x](https://docs.pytorch.org/vision/stable/models/shufflenetv2.html) from torchvision. Photos: cat, coffee, rocket, flower, temple. torchvision says the weights were ported from [Shufflenet-v2-Pytorch](https://github.com/ericsun99/Shufflenet-v2-Pytorch). | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `squeezenet` | values, all weights in 16 bits; 5 photos | [SqueezeNet 1.1](https://docs.pytorch.org/vision/stable/models/squeezenet.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `swin` | values, some weights; 5 photos | [Swin-T](https://docs.pytorch.org/vision/stable/models/swin_transformer.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `vgg` | values, some weights; 5 photos | [VGG11](https://docs.pytorch.org/vision/stable/models/vgg.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `vit` | all weights of a small model trained here; some 8x8 digits | [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) by E. Alpaydin and C. Kaynak, as copied in scikit-learn | This project's own model: [MIT](LICENSE). Digits: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Stated |
| `wide-resnet` | values, some weights; 5 photos | [Wide ResNet-50-2](https://docs.pytorch.org/vision/stable/models/wide_resnet.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `faster-rcnn` | values, some weights; 4 photos | [Faster R-CNN, MobileNet V3 large 320](https://docs.pytorch.org/vision/stable/models/faster_rcnn.html) from torchvision. Photos: cat, coffee, flower, astronaut | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `fcos` | values, some weights; 5 photos | [FCOS ResNet-50](https://docs.pytorch.org/vision/stable/models/fcos.html) from torchvision. Photos: cat, coffee, flower, temple, astronaut | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `retinanet` | values, some weights; 5 photos | [RetinaNet ResNet-50](https://docs.pytorch.org/vision/stable/models/retinanet.html) from torchvision. Photos: cat, coffee, flower, temple, astronaut | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `ssd` | values, some weights; 5 photos | [SSD300 VGG16](https://docs.pytorch.org/vision/stable/models/ssd.html) from torchvision. Photos: cat, coffee, flower, temple, astronaut | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `ssdlite` | values, some weights; 5 photos | [SSDlite320](https://docs.pytorch.org/vision/stable/models/ssdlite.html) from torchvision. Photos: cat, coffee, flower, temple, astronaut | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `mask-rcnn` | values, some weights; 5 photos | [Mask R-CNN ResNet-50](https://docs.pytorch.org/vision/stable/models/mask_rcnn.html) from torchvision. Photos: cat, coffee, flower, temple, astronaut | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `keypoint-rcnn` | values, some weights; 3 photos | [Keypoint R-CNN ResNet-50](https://docs.pytorch.org/vision/stable/models/keypoint_rcnn.html) from torchvision. Photos: astronaut, cat, flower | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `fcn` | values, some weights; 4 photos | [FCN ResNet-50](https://docs.pytorch.org/vision/stable/models/fcn.html) from torchvision. Photos: astronaut, cat, coffee, flower | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `deeplabv3` | values, some weights; 3 photos | [DeepLabV3 MobileNet V3](https://docs.pytorch.org/vision/stable/models/deeplabv3.html) from torchvision. Photos: astronaut, cat, coffee | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `lraspp` | values, some weights; 3 photos | [LRASPP MobileNet V3](https://docs.pytorch.org/vision/stable/models/lraspp.html) from torchvision. Photos: astronaut, cat, coffee | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `video-resnet` | values, some weights; frames of 3 clips | [R(2+1)D-18](https://docs.pytorch.org/vision/stable/models/video_resnet.html) from torchvision. Clips: horse (2 parts), surfing | Weights: [no licence stated](#weights-from-torchvision). Clips: [see clips](#clips) | Weights: not confirmed. Clips: stated |
| `s3d` | values, some weights; frames of 3 clips | [S3D](https://docs.pytorch.org/vision/stable/models/video_s3d.html) from torchvision. Clips: horse (2 parts), surfing | Weights: [no licence stated](#weights-from-torchvision). Clips: [see clips](#clips) | Weights: not confirmed. Clips: stated |
| `mvit` | values, some weights; frames of 3 clips | [MViT V2-S](https://docs.pytorch.org/vision/stable/models/video_mvit.html) from torchvision. Clips: horse (2 parts), surfing. torchvision names [SlowFast](https://github.com/facebookresearch/SlowFast) as the source, a repository under Apache 2.0. | Weights: [no licence stated](#weights-from-torchvision). Clips: [see clips](#clips) | Weights: not confirmed. Clips: stated |
| `swin3d` | values, some weights; frames of 3 clips | [Swin3D-T](https://docs.pytorch.org/vision/stable/models/video_swin_transformer.html) from torchvision. Clips: horse (2 parts), surfing. torchvision names [Video Swin Transformer](https://github.com/SwinTransformer/Video-Swin-Transformer) as the source, a repository under Apache 2.0. | Weights: [no licence stated](#weights-from-torchvision). Clips: [see clips](#clips) | Weights: not confirmed. Clips: stated |
| `raft` | values, some weights; 5 photos | [RAFT small](https://docs.pytorch.org/vision/stable/models/raft.html) from torchvision. Photos: cat, coffee, rocket, flower, temple. The photos were moved and cut to make pairs of pictures. | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `wav2letter` | 3 joined sounds; values and weights of a small model trained here | [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset), for the sounds and the training | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): name the source, share alike. See [spoken digits](#spoken-digits) | Stated |
| `deepspeech` | 3 joined sounds; values and weights of a small model trained here | [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset), for the sounds and the training | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): name the source, share alike. See [spoken digits](#spoken-digits) | Stated |
| `wav2vec2` | 2 sounds; values, some weights | [WAV2VEC2_ASR_BASE_960H](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.html) from torchaudio. [Speech](#speech): VOiCES and LibriSpeech | Weights: [MIT](https://github.com/facebookresearch/fairseq/blob/main/LICENSE). Sounds: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Stated |
| `hubert` | 2 sounds; values, some weights | [HUBERT_BASE](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.HUBERT_BASE.html) from torchaudio. [Speech](#speech): VOiCES and LibriSpeech | Weights: [MIT](https://github.com/facebookresearch/fairseq/blob/main/LICENSE). Sounds: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Stated |
| `conformer` | 3 joined sounds; values and weights of a small model trained here | [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset), for the sounds and the training | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): name the source, share alike. See [spoken digits](#spoken-digits) | Stated |
| `emformer` | 2 sounds; values, some weights | [EMFORMER_RNNT_BASE_LIBRISPEECH](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.EMFORMER_RNNT_BASE_LIBRISPEECH.html) from torchaudio. [Speech](#speech): VOiCES and LibriSpeech | Weights: [no licence stated](#weights-from-torchaudio). Sounds: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Weights: not confirmed. Sounds: stated |
| `rnnt` | 2 sounds; values, some weights | [EMFORMER_RNNT_BASE_LIBRISPEECH](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.EMFORMER_RNNT_BASE_LIBRISPEECH.html) from torchaudio. [Speech](#speech): VOiCES and LibriSpeech | Weights: [no licence stated](#weights-from-torchaudio). Sounds: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Weights: not confirmed. Sounds: stated |
| `tacotron2` | 9 sounds made by the model; values, some weights | [TACOTRON2_WAVERNN_CHAR_LJSPEECH](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.TACOTRON2_WAVERNN_CHAR_LJSPEECH.html) from torchaudio, trained on [LJSpeech](https://keithito.com/LJ-Speech-Dataset/). The sentences are our own | Weights: [no licence stated](#weights-from-torchaudio). LJSpeech: public domain | Weights: not confirmed. LJSpeech: stated |
| `wavernn` | 6 sounds made by the model; values, some weights | [TACOTRON2_WAVERNN_CHAR_LJSPEECH](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.TACOTRON2_WAVERNN_CHAR_LJSPEECH.html) from torchaudio, trained on [LJSpeech](https://keithito.com/LJ-Speech-Dataset/). The sentences are our own | Weights: [no licence stated](#weights-from-torchaudio). LJSpeech: public domain | Weights: not confirmed. LJSpeech: stated |
| `conv-tasnet` | 15 sounds: two voices, mixed and split again; values, some weights | [CONVTASNET_BASE_LIBRI2MIX](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX.html) from torchaudio. [Speech](#speech): VOiCES and LibriSpeech | Weights: [no licence stated](#weights-from-torchaudio). Sounds: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Weights: not confirmed. Sounds: stated |
| `hdemucs` | 17 sounds: 4 seconds of a song and its split parts; values | [HDEMUCS_HIGH_MUSDB](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.HDEMUCS_HIGH_MUSDB.html) from torchaudio. Song: "Bully" by Josh Woodward, from [the Internet Archive](https://archive.org/details/pandacd-707-the-shade-from-our-trees) | Weights: [no licence stated](#weights-from-torchaudio). Song: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed: cut to 4 seconds, made mono at a lower rate, split by the model | Weights: not confirmed. Song: stated |
| `squim-objective` | 19 sounds: a voice with added noise; values, some weights | [SQUIM_OBJECTIVE](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.SQUIM_OBJECTIVE.html) from torchaudio. [Speech](#speech): VOiCES and LibriSpeech | Weights: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sounds: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Stated |
| `squim-subjective` | 10 sounds: a voice, damaged in several ways; values, some weights | [SQUIM_SUBJECTIVE](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.SQUIM_SUBJECTIVE.html) from torchaudio. [Speech](#speech): VOiCES and LibriSpeech | Weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). **Not for commercial use**. Sounds: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Stated |
| `rnn` | all weights of a small model trained here; test values | Trained on the help texts in Python's standard library. The texts are not shipped | This project's own model: [MIT](LICENSE). Texts: [PSF License](https://docs.python.org/3/license.html) | Stated |
| `lstm` | all weights of a small model trained here; test values | Trained on the help texts in Python's standard library. The texts are not shipped | This project's own model: [MIT](LICENSE). Texts: [PSF License](https://docs.python.org/3/license.html) | Stated |
| `gru` | all weights of a small model trained here; test values | Trained on the help texts in Python's standard library. The texts are not shipped | This project's own model: [MIT](LICENSE). Texts: [PSF License](https://docs.python.org/3/license.html) | Stated |
| `transformer` | all weights of a small model trained here; test values | Trained on dates that the script writes itself | This project's own model: [MIT](LICENSE) | Own work |
| `quantization` | values, some weights; 5 photos | [8-bit MobileNet V2](https://docs.pytorch.org/vision/stable/models/mobilenetv2_quant.html) from torchvision. Photos: cat, coffee, rocket, flower, temple | Weights: [no licence stated](#weights-from-torchvision). Photos: [see photos](#photos) | Weights: not confirmed. Photos: stated |
| `gpt2` | values, some weights, word pieces | [GPT-2 small](https://huggingface.co/openai-community/gpt2) by OpenAI. The start sentences are our own | [Modified MIT](https://github.com/openai/gpt-2/blob/master/LICENSE). The model card says MIT | Stated |
| `bert` | values, some weights, word pieces | [BERT base, uncased](https://huggingface.co/google-bert/bert-base-uncased) by Google. It also holds some guesses made by GPT-2. The sentences are our own | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | Stated |
| `t5` | values, some weights, word pieces | [T5 small](https://huggingface.co/google-t5/t5-small) by Google. The task texts are our own | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | Stated |
| `llama` | values, some weights, word pieces | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) by Hugging Face. It has the Llama design but it is not a Meta model | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | Stated |
| `moe` | values and some weights of a small model trained here; four lines of text | Trained on the Shakespeare text from [char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) | This project's own model: [MIT](LICENSE). Text: the readme of char-rnn says MIT for the repository. It does not say which printed edition was used | Text edition: not confirmed |
| `unet` | all weights of a small model trained here; drawn pictures | Trained on pictures that the script draws itself | This project's own model: [MIT](LICENSE) | Own work |
| `stable-diffusion` | layer names, sizes and settings; the word pieces of three own sentences. No weights, no pictures | The config files of Stable Diffusion v1 ([model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)) | [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license), with rules on use | Stated |
| `gan` | all weights of small models trained here; some small pictures of clothes | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando | This project's own model: [MIT](LICENSE). Pictures: [MIT, © 2017 Zalando SE](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE) | Stated |
| `vae` | all weights of small models trained here; some small pictures of clothes | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando | This project's own model: [MIT](LICENSE). Pictures: [MIT, © 2017 Zalando SE](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE) | Stated |
| `yolo` | values, some weights; 5 photos | [YOLOX-Tiny](https://github.com/Megvii-BaseDetection/YOLOX) by Megvii. Photos: cat, coffee, flower, temple, astronaut | Weights: the repository is under [Apache 2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE). Photos: [see photos](#photos) | Stated for the repository, not for the weights file by itself |
| `clip` | values, some weights; 6 photos | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) by OpenAI. Photos: cat, coffee, rocket, flower, temple, astronaut. The sentences are our own | Weights: the repository is under [MIT](https://github.com/openai/CLIP/blob/main/LICENSE). The model card names no licence. Photos: [see photos](#photos) | Stated for the repository, not for the weights file by itself |
| `whisper` | 10 sounds: two voices, clean and with added noise; values, some weights, word pieces | [Whisper tiny](https://huggingface.co/openai/whisper-tiny) by OpenAI. [Speech](#speech): VOiCES and LibriSpeech | Weights: [MIT](https://github.com/openai/whisper/blob/main/LICENSE). The copy on Hugging Face says Apache 2.0. Sounds: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Stated |
| `sam` | values, some weights; 5 photos | [SAM ViT-B](https://huggingface.co/facebook/sam-vit-base) by Meta AI. Photos: cat, coffee, rocket, flower, temple | Weights: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Photos: [see photos](#photos) | Stated |
| `dlrm` | 120 film titles with genres and rating counts; the ratings of 8 people under new numbers; values and some weights of a small model trained here | [MovieLens ml-latest-small](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) by GroupLens, University of Minnesota | [MovieLens terms](#movielens). **Not for commercial use** without permission | Stated |
| `covers` | 67 pictures of the pages, one for each explainer | Made from the pages of this project | A picture that shows a photo, a sound or values of a model keeps the terms of that folder. This matters most for `squim-subjective` and `dlrm` | See each folder |

## Weights from torchvision

The [torchvision readme](https://github.com/pytorch/vision/blob/main/README.md#pre-trained-model-license) gives no single licence for the weights. It says that pre-trained models may have their own licences or terms, which can come from the data they were trained on, and that you must check this yourself. The library's code is under BSD 3-Clause.

It names one special case: the SWAG weights are under CC BY-NC 4.0. **No SWAG weights are used here.** The RegNet page shows the published size, work and accuracy of a SWAG model as facts, and the Vision Transformer page uses a small model trained here.

For all other torchvision weights in the table we found no licence statement, so they are marked "not confirmed".

## Weights from torchaudio

The [torchaudio readme](https://github.com/pytorch/audio/blob/main/README.md) says the same as torchvision. The library's code is under BSD 2-Clause. The documents of the library name a licence for these weights:

- Wav2Vec2 and HuBERT: MIT, first published by their authors in fairseq.
- SQUIM Objective: CC BY 4.0.
- SQUIM Subjective: CC BY-NC 4.0.

They name none for Emformer RNN-T, Conv-TasNet, Hybrid Demucs, Tacotron2 and WaveRNN. The [Demucs code](https://github.com/facebookresearch/demucs) is under MIT.

## Photos

| Photo | Author | Licence | Source |
|---|---|---|---|
| cat | Stefan van der Walt | CC0 | [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html), `chelsea` |
| coffee | Rachel Michetti, courtesy of Pikolo Espresso Bar | CC0 | [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html), `coffee` |
| rocket | SpaceX | Public domain, as scikit-image says | [SpaceX on Flickr](https://www.flickr.com/photos/spacexphotos/16511594820/), by scikit-image |
| astronaut (Eileen Collins) | NASA | Public domain, as scikit-image says. [NASA's rules](https://www.nasa.gov/nasa-brand-center/images-and-media/): do not suggest that NASA supports you | [NASA on Flickr](https://flic.kr/p/r9qvLn), by scikit-image |
| temple | Daniel Büchele (danielbuechele) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | [Flickr](https://www.flickr.com/photos/danielbuechele/6061409035/), by scikit-learn (`china.jpg`) |
| flower | Vultilion | scikit-learn says [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The Flickr page now says [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) | [Flickr](https://www.flickr.com/photos/vultilion/6056698931/), by scikit-learn (`flower.jpg`) |

We made the photos smaller and cropped them for most models. For `raft` we also moved them.

## Clips

- Horse and rider, two parts: "Pferd und Reiter Springen über ein Hindernis" by Ottomar Anschütz, 1888. Public domain. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Pferd_und_Reiter_Springen_uber_ein_Hindernis.webm)
- Surfing: "Body surfing a wave" by JaredMcKenzie, 2026. [CC0](https://creativecommons.org/publicdomain/zero/1.0/). [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Body_surfing_a_wave.webm)

We cut short parts and stored single frames in the size each model needs.

## Speech

- **VOiCES**, sample sp0307-ch127535-sg0042, from PyTorch's audio tutorials. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [iqtlabs.github.io/voices](https://iqtlabs.github.io/voices/)
- **LibriSpeech**, recording 1688-142285-0007, from the same tutorials. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Panayotov, Chen, Povey and Khudanpur, 2015. [openslr.org/12](https://www.openslr.org/12)

We cut them, changed their loudness or rate, mixed them, added noise or damaged them. Each page says what was done.

The voices on the Tacotron2 and WaveRNN pages are made by a model. It learned from [LJSpeech](https://keithito.com/LJ-Speech-Dataset/), which is in the public domain.

## Spoken digits

[Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) by Zohar Jackson and others, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We joined single recordings, made them equally loud and added very soft noise. The joined sounds in `wav2letter`, `deepspeech` and `conformer` are under the same licence.

Three small models were trained on this data. It is not settled whether such weights count as a changed version of the data. To be safe, use them under CC BY-SA 4.0 too.

## MovieLens

The folder `dlrm` holds a small extract of MovieLens ml-latest-small. The [readme of the data set](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) allows research use under conditions. In short:

- Do not say or hint that the University of Minnesota or GroupLens supports you.
- Name the data set in publications that use it.
- You may pass the data on, also in changed form, but only under these same conditions.
- No commercial use, and no use that brings in money, without permission from GroupLens.
- The data comes without any warranty.

**The extract in this repository is passed on under these same conditions, not under MIT.** The people in the data set have no names. We show 8 of them under new numbers.

Source: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872

## Packages

The site also uses packages from npm. They are not in this repository, but a build contains parts of them: React (MIT), and the fonts Atkinson Hyperlegible Next and JetBrains Mono (SIL Open Font License 1.1). Each package brings its own licence text.

## MIT notices

These parts are under the MIT licence of their owners:

- Fashion-MNIST: Copyright © 2017 Zalando SE, https://tech.zalando.com
- Wav2Vec2 and HuBERT (fairseq): Copyright (c) Facebook, Inc. and its affiliates.
- CLIP: Copyright (c) 2021 OpenAI
- Whisper: Copyright (c) 2022 OpenAI
- GPT-2 (Modified MIT): Software Copyright (c) 2019 OpenAI. The [original text](https://github.com/openai/gpt-2/blob/master/LICENSE) also asks people to use GPT-2 responsibly and to say clearly when content was made with it.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
