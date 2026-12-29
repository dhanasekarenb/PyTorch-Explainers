import { lazy, type ComponentType, type LazyExoticComponent } from 'react';

/**
 * Every explainer, built or planned. The core list is every model family in torchvision and torchaudio plus the
 * recurrent and Transformer layers of torch.nn (read from the docs on 2026-12-28); "Famous models" are not part of PyTorch.
 * An entry is ready when it has a `page`. Sizes of one design (ResNet-18 to 152) share one entry.
 */
export type Kind = 'live' | 'recorded' | 'structure';
export interface Entry {
  id: string;
  name: string;
  about: string;
  kind?: Kind;
  page?: LazyExoticComponent<ComponentType>;
}
export interface Group {
  id: string;
  name: string;
  source: string;
  entries: Entry[];
}
const e = (id: string, name: string, about: string): Entry => ({ id, name, about });

export const GROUPS: Group[] = [
  {
    id: 'classify',
    name: 'Naming what is in a picture',
    source: 'torchvision',
    entries: [
      {
        ...e('alexnet', 'AlexNet', 'The network that started the deep learning boom'),
        kind: 'recorded',
        page: lazy(() => import('./models/alexnet/Page')),
      },
      {
        ...e('convnext', 'ConvNeXt', 'A convolution network rebuilt with Transformer ideas'),
        kind: 'recorded',
        page: lazy(() => import('./models/convnext/Page')),
      },
      {
        ...e('densenet', 'DenseNet', 'Every layer sees the output of all layers before it'),
        kind: 'recorded',
        page: lazy(() => import('./models/densenet/Page')),
      },
      {
        ...e('efficientnet', 'EfficientNet', 'Grows depth, width and picture size together'),
        kind: 'recorded',
        page: lazy(() => import('./models/efficientnet/Page')),
      },
      {
        ...e('efficientnetv2', 'EfficientNetV2', 'EfficientNet made faster to train'),
        kind: 'recorded',
        page: lazy(() => import('./models/efficientnetv2/Page')),
      },
      {
        ...e('googlenet', 'GoogLeNet', 'Looks at several scales side by side'),
        kind: 'recorded',
        page: lazy(() => import('./models/googlenet/Page')),
      },
      {
        ...e('inception-v3', 'Inception V3', 'Splits big filters into cheaper small ones'),
        kind: 'recorded',
        page: lazy(() => import('./models/inception-v3/Page')),
      },
      {
        ...e('maxvit', 'MaxViT', 'Attention in local blocks, then across a wide grid'),
        kind: 'recorded',
        page: lazy(() => import('./models/maxvit/Page')),
      },
      {
        ...e('mnasnet', 'MNASNet', 'A phone-sized design found by automatic search'),
        kind: 'recorded',
        page: lazy(() => import('./models/mnasnet/Page')),
      },
      {
        ...e('mobilenet-v2', 'MobileNet V2', 'Thin layers with wide, cheap middles'),
        kind: 'recorded',
        page: lazy(() => import('./models/mobilenet-v2/Page')),
      },
      {
        ...e('mobilenet-v3', 'MobileNet V3', 'MobileNet tuned by search, with channel attention'),
        kind: 'recorded',
        page: lazy(() => import('./models/mobilenet-v3/Page')),
      },
      {
        ...e('regnet', 'RegNet', 'A whole family drawn from one simple rule'),
        kind: 'recorded',
        page: lazy(() => import('./models/regnet/Page')),
      },
      {
        ...e('resnet', 'ResNet', 'Shortcuts that let very deep networks work'),
        kind: 'recorded',
        page: lazy(() => import('./models/resnet/Page')),
      },
      {
        ...e('resnext', 'ResNeXt', 'ResNet blocks split into parallel groups'),
        kind: 'recorded',
        page: lazy(() => import('./models/resnext/Page')),
      },
      {
        ...e('shufflenet-v2', 'ShuffleNet V2', 'Shuffles channels so cheap groups can share'),
        kind: 'recorded',
        page: lazy(() => import('./models/shufflenet-v2/Page')),
      },
      {
        ...e('squeezenet', 'SqueezeNet', 'AlexNet accuracy with 50 times fewer weights'),
        kind: 'live',
        page: lazy(() => import('./models/squeezenet/Page')),
      },
      {
        ...e('swin', 'Swin Transformer', 'Attention inside windows that shift'),
        kind: 'recorded',
        page: lazy(() => import('./models/swin/Page')),
      },
      {
        ...e('vgg', 'VGG', 'Only small filters, stacked deep'),
        kind: 'recorded',
        page: lazy(() => import('./models/vgg/Page')),
      },
      {
        ...e('vit', 'Vision Transformer', 'Cuts a picture into patches and lets them talk'),
        kind: 'live',
        page: lazy(() => import('./models/vit/Page')),
      },
      {
        ...e('wide-resnet', 'Wide ResNet', 'Fewer layers, more channels'),
        kind: 'recorded',
        page: lazy(() => import('./models/wide-resnet/Page')),
      },
    ],
  },
  {
    id: 'find',
    name: 'Finding and outlining things',
    source: 'torchvision',
    entries: [
      {
        ...e('faster-rcnn', 'Faster R-CNN', 'Proposes regions, then names each one'),
        kind: 'recorded',
        page: lazy(() => import('./models/faster-rcnn/Page')),
      },
      {
        ...e('fcos', 'FCOS', 'Boxes from every point, with no preset shapes'),
        kind: 'recorded',
        page: lazy(() => import('./models/fcos/Page')),
      },
      {
        ...e('retinanet', 'RetinaNet', 'Learns more from the hard examples'),
        kind: 'recorded',
        page: lazy(() => import('./models/retinanet/Page')),
      },
      {
        ...e('ssd', 'SSD', 'Finds objects at many sizes in one pass'),
        kind: 'recorded',
        page: lazy(() => import('./models/ssd/Page')),
      },
      {
        ...e('ssdlite', 'SSDlite', 'SSD made small enough for a phone'),
        kind: 'recorded',
        page: lazy(() => import('./models/ssdlite/Page')),
      },
      {
        ...e('mask-rcnn', 'Mask R-CNN', 'Boxes, plus the exact shape of each object'),
        kind: 'recorded',
        page: lazy(() => import('./models/mask-rcnn/Page')),
      },
      {
        ...e('keypoint-rcnn', 'Keypoint R-CNN', 'Finds the joints of each person'),
        kind: 'recorded',
        page: lazy(() => import('./models/keypoint-rcnn/Page')),
      },
      {
        ...e('fcn', 'FCN', 'Labels every pixel using only convolutions'),
        kind: 'recorded',
        page: lazy(() => import('./models/fcn/Page')),
      },
      {
        ...e('deeplabv3', 'DeepLabV3', 'Filters with gaps, to see wider'),
        kind: 'recorded',
        page: lazy(() => import('./models/deeplabv3/Page')),
      },
      {
        ...e('lraspp', 'LRASPP', 'Fast pixel labels for phones'),
        kind: 'recorded',
        page: lazy(() => import('./models/lraspp/Page')),
      },
    ],
  },
  {
    id: 'video',
    name: 'Video and motion',
    source: 'torchvision',
    entries: [
      {
        ...e('video-resnet', 'Video ResNet', 'Filters that also move through time'),
        kind: 'recorded',
        page: lazy(() => import('./models/video-resnet/Page')),
      },
      {
        ...e('s3d', 'S3D', 'Handles space and time in separate steps'),
        kind: 'recorded',
        page: lazy(() => import('./models/s3d/Page')),
      },
      {
        ...e('mvit', 'MViT', 'A Transformer that shrinks space as it deepens'),
        kind: 'recorded',
        page: lazy(() => import('./models/mvit/Page')),
      },
      {
        ...e('swin3d', 'Video Swin Transformer', 'Shifting windows across frames'),
        kind: 'recorded',
        page: lazy(() => import('./models/swin3d/Page')),
      },
      {
        ...e('raft', 'RAFT', 'Refines the motion of every pixel again and again'),
        kind: 'recorded',
        page: lazy(() => import('./models/raft/Page')),
      },
    ],
  },
  {
    id: 'audio',
    name: 'Speech and sound',
    source: 'torchaudio',
    entries: [
      {
        ...e('wav2letter', 'Wav2Letter', 'Speech to letters with convolutions only'),
        kind: 'recorded',
        page: lazy(() => import('./models/wav2letter/Page')),
      },
      {
        ...e('deepspeech', 'DeepSpeech', 'An early end-to-end speech reader'),
        kind: 'recorded',
        page: lazy(() => import('./models/deepspeech/Page')),
      },
      {
        ...e('wav2vec2', 'Wav2Vec2', 'Learns speech by filling in hidden parts'),
        kind: 'recorded',
        page: lazy(() => import('./models/wav2vec2/Page')),
      },
      {
        ...e('hubert', 'HuBERT', 'Learns by guessing its own sound groups'),
        kind: 'recorded',
        page: lazy(() => import('./models/hubert/Page')),
      },
      {
        ...e('conformer', 'Conformer', 'Convolution and attention in one block'),
        kind: 'recorded',
        page: lazy(() => import('./models/conformer/Page')),
      },
      {
        ...e('emformer', 'Emformer', 'Attention for speech as it streams in'),
        kind: 'recorded',
        page: lazy(() => import('./models/emformer/Page')),
      },
      {
        ...e('rnnt', 'RNN-T', 'Writes words while you are still talking'),
        kind: 'recorded',
        page: lazy(() => import('./models/rnnt/Page')),
      },
      {
        ...e('tacotron2', 'Tacotron2', 'Turns text into a picture of sound'),
        kind: 'recorded',
        page: lazy(() => import('./models/tacotron2/Page')),
      },
      {
        ...e('wavernn', 'WaveRNN', 'Builds a sound wave one sample at a time'),
        kind: 'recorded',
        page: lazy(() => import('./models/wavernn/Page')),
      },
      {
        ...e('conv-tasnet', 'Conv-TasNet', 'Pulls mixed voices apart'),
        kind: 'recorded',
        page: lazy(() => import('./models/conv-tasnet/Page')),
      },
      {
        ...e('hdemucs', 'Hybrid Demucs', 'Splits a song into its instruments'),
        kind: 'recorded',
        page: lazy(() => import('./models/hdemucs/Page')),
      },
      {
        ...e('squim-objective', 'SQUIM Objective', 'Scores sound quality without the original'),
        kind: 'recorded',
        page: lazy(() => import('./models/squim-objective/Page')),
      },
      {
        ...e('squim-subjective', 'SQUIM Subjective', 'Guesses how a listener would rate a sound'),
        kind: 'recorded',
        page: lazy(() => import('./models/squim-subjective/Page')),
      },
    ],
  },
  {
    id: 'sequence',
    name: 'Text and sequences',
    source: 'torch.nn',
    entries: [
      {
        ...e('rnn', 'RNN', 'The simplest network with a memory'),
        kind: 'live',
        page: lazy(() => import('./models/rnn/Page')),
      },
      {
        ...e('lstm', 'LSTM', 'Gates decide what to forget, store and show'),
        kind: 'live',
        page: lazy(() => import('./models/lstm/Page')),
      },
      {
        ...e('gru', 'GRU', 'LSTM with fewer gates'),
        kind: 'live',
        page: lazy(() => import('./models/gru/Page')),
      },
      {
        ...e('transformer', 'Transformer', 'Encoder and decoder joined by attention'),
        kind: 'live',
        page: lazy(() => import('./models/transformer/Page')),
      },
    ],
  },
  {
    id: 'smaller',
    name: 'Making models smaller',
    source: 'torchvision',
    entries: [
      {
        ...e('quantization', 'Quantized models', 'The same networks with 8-bit numbers'),
        kind: 'recorded',
        page: lazy(() => import('./models/quantization/Page')),
      },
    ],
  },
  {
    id: 'famous',
    name: 'Famous models',
    source: 'not part of PyTorch',
    entries: [
      {
        ...e('gpt2', 'GPT-2', 'Writes text one piece at a time'),
        kind: 'recorded',
        page: lazy(() => import('./models/gpt2/Page')),
      },
      {
        ...e('bert', 'BERT', 'Reads a sentence in both directions'),
        kind: 'recorded',
        page: lazy(() => import('./models/bert/Page')),
      },
      {
        ...e('t5', 'T5', 'Treats every task as text in, text out'),
        kind: 'recorded',
        page: lazy(() => import('./models/t5/Page')),
      },
      {
        ...e('llama', 'Llama', 'What changed since GPT-2, shown on a small open model'),
        kind: 'recorded',
        page: lazy(() => import('./models/llama/Page')),
      },
      {
        ...e('moe', 'Mixture of experts', 'Sends each letter to a few specialists'),
        kind: 'recorded',
        page: lazy(() => import('./models/moe/Page')),
      },
      {
        ...e('unet', 'U-Net', 'Squeezes a picture down, then rebuilds it'),
        kind: 'live',
        page: lazy(() => import('./models/unet/Page')),
      },
      {
        ...e('stable-diffusion', 'Stable Diffusion', 'Turns noise into a picture from words'),
        kind: 'structure',
        page: lazy(() => import('./models/stable-diffusion/Page')),
      },
      {
        ...e('gan', 'GAN', 'A forger and a detective train each other'),
        kind: 'live',
        page: lazy(() => import('./models/gan/Page')),
      },
      {
        ...e('vae', 'VAE', 'Squeezes data into a smooth map you can walk'),
        kind: 'live',
        page: lazy(() => import('./models/vae/Page')),
      },
      {
        ...e('yolo', 'YOLO', 'Finds objects in one fast look'),
        kind: 'recorded',
        page: lazy(() => import('./models/yolo/Page')),
      },
      {
        ...e('clip', 'CLIP', 'Puts pictures and words on the same map'),
        kind: 'recorded',
        page: lazy(() => import('./models/clip/Page')),
      },
      {
        ...e('whisper', 'Whisper', 'Speech to text in many languages'),
        kind: 'recorded',
        page: lazy(() => import('./models/whisper/Page')),
      },
      {
        ...e('sam', 'SAM', 'Cuts out whatever you point at'),
        kind: 'recorded',
        page: lazy(() => import('./models/sam/Page')),
      },
      {
        ...e('dlrm', 'DLRM', 'Recommends what you might click next'),
        kind: 'recorded',
        page: lazy(() => import('./models/dlrm/Page')),
      },
    ],
  },
];
export const ENTRIES = GROUPS.flatMap((g) => g.entries);
export const READY = ENTRIES.filter((x) => x.page);
