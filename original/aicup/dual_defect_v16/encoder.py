"""Encode panel interiors into a 6 x 4 grid with a fixed, pretrained visual backbone."""
import argparse
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'assets'
GRID = (6, 4)
STYLE_VIEWS = ('native', 'stress')
# Histogram rank is already computed inside each IR frame during rectification.
THERMAL_LUT = cv2.cvtColor(cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None],
                                             cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2GRAY).reshape(256)


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def write_json(path, content):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    temp.replace(path)


def manifest():
    with gzip.open(ASSETS / 'manifest.json.gz', 'rt', encoding='utf-8') as src:
        return json.load(src)


def stress_view(bgr, mod):
    if mod == 'EO':
        small = cv2.resize(bgr, (72, 112), interpolation=cv2.INTER_AREA)
        view = cv2.resize(small, (140, 224), interpolation=cv2.INTER_LINEAR)
        # Moderate veiling glare compresses contrast in the small-module camera.
        return cv2.convertScaleAbs(view, alpha=.84, beta=19)
    # Simulate a false-colour display followed by luminance extraction and JPEG/scale loss.
    warm = THERMAL_LUT[bgr[:, :, 0]]
    warm = cv2.resize(warm, (46, 74), interpolation=cv2.INTER_AREA)
    warm = cv2.resize(warm, (140, 224), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor((warm // 4) * 4, cv2.COLOR_GRAY2BGR)


def appearance(bgr, light):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.
    field = cv2.resize(gray, (48, 76), interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(field, (0, 0), 2.3)
    local = field - smooth
    quantiles = [.02, .1, .5, .9, .98]
    return np.float32([*light, *np.quantile(field, quantiles), *np.quantile(local, quantiles),
                       local.std(), smooth.std()])


class Encoder(nn.Module):
    def __init__(self, name, source=None):
        super().__init__()
        self.name = name
        if name == 'resnet18':
            from torchvision.models import ResNet18_Weights, resnet18
            bundled = HERE / 'reference/resnet18-f37072fd.pth'
            if bundled.is_file():
                if not digest(bundled).startswith('f37072fd'):
                    raise ValueError('Bundled ResNet18 weights differ from torchvision ImageNet V1')
                net = resnet18(weights=None)
                net.load_state_dict(torch.load(bundled, map_location='cpu', weights_only=True))
            else:
                net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(*list(net.children())[:7])
            self.channels = 256
            self.version = 'torchvision/resnet18-f37072fd'
        else:
            from transformers import Dinov2Model
            self.backbone = Dinov2Model.from_pretrained(source or 'facebook/dinov2-base')
            cfg = self.backbone.config
            if cfg.patch_size != 14:
                raise ValueError('The DINOv2 input uses 14-pixel patches.')
            self.channels = cfg.hidden_size
            self.version = getattr(cfg, '_commit_hash', None) or source or 'facebook/dinov2-base'
            if source and Path(source).is_dir():
                weights = sorted(Path(source).glob('*.safetensors')) or sorted(Path(source).glob('*.bin'))
                if not weights:
                    raise ValueError('Missing weights at local DINO model path.')
                self.version = ':'.join(digest(path) for path in weights)
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, pixels):
        x = pixels.permute(0, 3, 1, 2).float().div_(255)
        if self.name == 'resnet18':
            x = F.interpolate(x, (160, 100), mode='bilinear', align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        if self.name == 'resnet18':
            grid = self.backbone(x)
        else:
            tokens = self.backbone(pixel_values=x).last_hidden_state[:, 1:]
            grid = tokens.transpose(1, 2).reshape(x.shape[0], self.channels, x.shape[2] // 14, x.shape[3] // 14)
        pooled = F.adaptive_avg_pool2d(grid, GRID).flatten(2).transpose(1, 2)
        return F.layer_norm(pooled.float(), (self.channels,))


@torch.inference_mode()
def encode(cfg, data, work):
    cache = work / 'features'
    cache.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    model = Encoder(cfg.encoder, cfg.model_path).eval().to(device)
    n = len(data['panels'])
    settings = dict(encoder=cfg.encoder, weights=model.version, manifest=digest(ASSETS/'manifest.json.gz'),
                    crops=digest(ASSETS/'crops.zip'), implementation=digest(Path(__file__)),
                    channels=model.channels, count=n, device_type=device.type, torch=str(torch.__version__))
    conf = cache / 'cursor.json'
    offset = 0
    if conf.exists():
        saved = json.loads(conf.read_text())
        if saved['settings'] != settings:
            raise ValueError('The feature cache belongs to a different run. Choose another --work directory.')
        offset = saved['next']
    mode = 'r+' if offset else 'w+'
    vectors = np.lib.format.open_memmap(cache/'vectors.npy', mode=mode, dtype=np.float16,
                                         shape=(n, 2, 24, model.channels))
    features = np.lib.format.open_memmap(cache/'appearance.npy', mode=mode, dtype=np.float32, shape=(n, 2, 16))
    start = time.monotonic()
    step = max(1, cfg.batch // 2)
    with zipfile.ZipFile(ASSETS/'crops.zip') as archive:
        if len(archive.infolist()) != n:
            raise ValueError('Crop count differs from manifest.')
        for block in range(offset, n, 512):
            stop = min(block + 512, n)
            for i in range(block, stop, step):
                inputs = []
                end = min(stop, i + step)
                for j in range(i, end):
                    panel = data['panels'][j]
                    bgr = cv2.imdecode(np.frombuffer(archive.read(f'{j}.jpg'), np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None or bgr.shape != (224, 140, 3):
                        raise ValueError(f'Invalid crop {j}')
                    for v, img in enumerate((bgr, stress_view(bgr, panel['mod']))):
                        inputs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                        features[j, v] = appearance(img, panel['light'])
                pixels = torch.from_numpy(np.stack(inputs)).to(device)
                with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                    grid = model(pixels)
                if not torch.isfinite(grid).all():
                    raise ValueError('Non-finite visual embedding')
                vectors[i:end] = grid.reshape(end-i, 2, 24, model.channels).cpu().numpy()
            vectors.flush()
            features.flush()
            write_json(conf, dict(settings=settings, next=stop))
            if stop == n or block % 2048 == 0:
                rate = (stop-offset) / max(.01, time.monotonic()-start)
                print(f'Encoded {stop}/{n} panels, {rate:.1f} panels/s', flush=True)
    return settings


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--encoder', choices=['resnet18','dinov2'], default='dinov2')
    p.add_argument('--model-path', help='Optional local Hugging Face DINOv2 model directory')
    p.add_argument('--batch', type=int, default=32, help='Visual inputs per batch, including both views')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--work', type=Path)
    return p


def setup(cfg):
    if cfg.batch < 2:
        raise ValueError('--batch must be at least 2 for the paired views')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    folder = cfg.work or HERE / ('work_' + cfg.encoder)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


if __name__ == '__main__':
    args = parser().parse_args()
    folder = setup(args)
    with (folder / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        encode(args, manifest(), folder)
