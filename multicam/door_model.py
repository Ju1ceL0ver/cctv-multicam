"""The live door model: doorseg_c (YOLO26s-seg on 17 channels + a displacement head), the channels it is fed,
its prediction, the owner's door zones and the masked crop the role model looks at.

Taken unchanged from the research code (branch research: door_seg.py, door_seg_fast.py, door_live_bench.py,
staff_masked.py); only what the live door uses. How it works -- docs/OPERATIONS.md, history -- docs/HISTORY.md."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------- the network (door_seg.py)

W, H, HP = 1280, 720, 736

MW, MH = W // 4, HP // 4                 # the masks: stride 4 (320 x 184), as YOLO's proto

GW, GH = W // 8, HP // 8                 # the displacements: stride 8 (160 x 92)

PAST, FUT = (1, 2, 3, 4, 5), (1, 2, 3, 4, 5)   # the owner: every frame from t-5 to t+5 (0.4 s each way)

C = 3 + 3 + len(PAST) + len(FUT) + 1

OFF_SCALE = 16.0                         # input pixels per unit of the displacement head

DIFF_GAIN = 4                            # differences are small: x4, clipped to 255

BGS = ROOT / 'data' / 'seg_datasets' / 'backgrounds'

_BG = {}

def background(day, cam):
    """the day's empty hall of the camera (median of its 15-minute backgrounds), 1280 x 720 BGR; another day's when
    the day has none"""
    key = (day, cam)
    if key not in _BG:
        fs = sorted(BGS.glob('%s_%s_*.jpg' % (day, cam))) or sorted(BGS.glob('*_%s_*.jpg' % cam))
        ims = [cv2.resize(cv2.imread(str(f)), (W, H), interpolation=cv2.INTER_AREA) for f in fs[:: max(1, len(fs) // 9)]]
        ims = [i for i in ims if i is not None]
        _BG[key] = np.median(np.stack(ims), 0).astype(np.uint8) if ims else np.zeros((H, W, 3), np.uint8)
    return _BG[key]

def _grey(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)

def _weights(name):
    """COCO weights the network is built from (the checkpoint then replaces them): the models folder, this folder,
    or ultralytics' own download as the last resort."""
    import settings
    for p in (Path(settings.MODELS) / name, ROOT / name):
        if p.exists():
            return str(p)
    return name


def build(weights='yolo26s-seg.pt', cfg='yolo26s-seg.yaml'):
    """YOLO26s-seg with C input channels, one class, COCO weights: the first convolution keeps RGB and starts the
    other channels at zero (the start does not spoil what COCO knows); the class layers keep COCO's person."""
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import SegmentationModel
    m = SegmentationModel(cfg, ch=C, nc=1, verbose=False)
    src = YOLO(_weights(weights)).model.state_dict()
    own = m.state_dict()
    put = {}
    for k_, v in src.items():
        if k_ not in own:
            continue
        o = own[k_]
        if v.shape == o.shape:
            put[k_] = v
        elif v.dim() == 4 and v.shape[1] == 3 and o.shape[1] == C and v.shape[0] == o.shape[0]:
            w = torch.zeros_like(o)
            w[:, :3] = v
            put[k_] = w
        elif v.shape[0] == 80 and o.shape[0] == 1 and v.shape[1:] == o.shape[1:]:
            put[k_] = v[:1]
    m.load_state_dict(put, strict=False)
    m.args = get_cfg(overrides={'overlap_mask': True, 'epochs': 30})
    m.n_loaded = (len(put), len(own))
    return m

class DoorSeg:
    """the segmenter + the displacement head on its stride-8 features (taken on the way into YOLO's head)"""

    def __init__(self, dev, weights='yolo26s-seg.pt'):
        import torch
        import torch.nn as nn
        self.yolo = build(weights).to(dev)
        self.feat = None
        self.yolo.model[-1].register_forward_pre_hook(lambda mod, a: setattr(self, 'feat', a[0][0]))
        with torch.no_grad():
            self.yolo.eval()
            self.yolo(torch.zeros(1, C, HP, W, device=dev))
        c3 = self.feat.shape[1]
        self.off = nn.Sequential(nn.Conv2d(c3, 96, 3, padding=1), nn.SiLU(), nn.Conv2d(96, 96, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(96, 4, 1)).to(dev)
        nn.init.zeros_(self.off[-1].weight)
        nn.init.zeros_(self.off[-1].bias)

    def parameters(self):
        return list(self.yolo.parameters()) + list(self.off.parameters())

    def state(self):
        return {'yolo': self.yolo.state_dict(), 'off': self.off.state_dict()}

    def load(self, st):
        self.yolo.load_state_dict(st['yolo'])
        self.off.load_state_dict(st['off'])

# ---------------------------------------------------------------- its input and output (door_seg_fast.py)

def previous_union(predictions):
    import cv2
    import door_model as S
    small = np.zeros((S.H // 4, S.W // 4), np.uint8)
    for p in predictions:
        small |= p[0][:S.H // 4].astype(np.uint8)
    return cv2.resize(small, (S.W, S.H), interpolation=cv2.INTER_NEAREST)

class GPUChannels:
    """Copy each decoded BGR+OpenCV grey once; build identical channels on GPU."""
    def __init__(self, background, device='cuda', channels_last=False):
        import torch
        import door_model as S
        self.device = device
        self.channels_last = channels_last
        self.background = torch.from_numpy(background[:, :, ::-1].copy().transpose(2, 0, 1)).to(device)
        self.frames = {}
        self.image = torch.zeros((1, S.C, S.HP, S.W), dtype=torch.uint8, device=device)

    def __call__(self, frames, prev):
        import torch
        import door_model as S
        current = {id(f): f for f in frames.values()}
        self.frames = {k: v for k, v in self.frames.items() if k in current}
        for k, f in current.items():
            if k not in self.frames:
                packed = np.concatenate([f, S._grey(f)[:, :, None]], axis=2)
                gpu = torch.from_numpy(packed).to(self.device)
                self.frames[k] = (f, gpu[:, :, :3], gpu[:, :, 3].to(torch.int16))
        out = self.image[0]
        bgr, grey = self.frames[id(frames[0])][1:]
        out[:3, :S.H] = bgr.flip(2).permute(2, 0, 1)
        out[3:6, :S.H] = self.background
        for c, offset in enumerate(tuple(-k for k in S.PAST) + S.FUT, 6):
            d = (grey - self.frames[id(frames[offset])][2]).abs() * S.DIFF_GAIN
            out[c, :S.H] = d.clamp(max=255).to(torch.uint8)
        if isinstance(prev, np.ndarray):
            prev = torch.from_numpy(prev).to(self.device)
        out[-1, :S.H] = prev.to(torch.uint8) * 255
        image = self.image.float().div_(255)
        return image.contiguous(memory_format=torch.channels_last) if self.channels_last else image

# ---------------------------------------------------------------- one call, the zones (door_live_bench.py)

class Net:
    """the model behind one call: img (1, 17, 736, 1280) float -> (det, proto, off) as door_seg_fast.predict wants"""
    def __init__(self, net, variant):
        import torch
        self.net, self.variant = net, variant
        net_ = net

        class Wrap(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.yolo, s.off = net_.yolo, net_.off
            def forward(s, x):
                o = s.yolo(x)
                return o[0][0], o[0][1], s.off(net_.feat)
        self.wrap = Wrap().eval()
        self.fn = self.wrap        # eager; torch.compile fails on Windows, TensorRT gave +2-7 % (docs/HISTORY.md)

    def predict(self, img, thr=.4):
        """door_seg_fast.predict on (det, proto, off) from any variant"""
        import torch
        import door_model as S
        det, proto, off = self.fn(img)
        det, proto, off = det[0].float(), proto[0].float(), off[0].float() * S.OFF_SCALE
        det = det[det[:, 4] >= thr]
        if not len(det):
            return []
        logits = (det[:, 6:] @ proto.flatten(1)).view(-1, S.MH, S.MW)
        boxes = det[:, :4]
        x = torch.arange(S.MW, device=img.device)[None, None, :]; y = torch.arange(S.MH, device=img.device)[None, :, None]
        lo = torch.trunc(boxes[:, :2] / 4).clamp(min=0); hi = torch.ceil(boxes[:, 2:] / 4)
        masks = (logits.sigmoid() > .5) & (x >= lo[:, 0, None, None]) & (x < hi[:, 0, None, None]) & (y >= lo[:, 1, None, None]) & (y < hi[:, 1, None, None])
        cells = masks[:, ::2, ::2].flatten(1).float(); n = cells.sum(1)
        offsets = cells @ off.flatten(1).T / n[:, None].clamp(min=1)
        cy = ((boxes[:, 1] + boxes[:, 3]) / 16).long().clamp(0, S.GH - 1); cx = ((boxes[:, 0] + boxes[:, 2]) / 16).long().clamp(0, S.GW - 1)
        offsets = torch.where(n[:, None] > 0, offsets, off[:, cy, cx].T)
        md, dd, od = masks.cpu().numpy(), det[:, :5].cpu().numpy(), offsets.cpu().numpy()
        return [(md[i], dd[i, :4].astype(float), float(dd[i, 4]), od[i, :2], od[i, 2:]) for i in range(len(dd))]

class Zones:
    def __init__(self):
        Z = json.load(open(ROOT / 'data/door_v2/door_lines_owner.json', encoding='utf-8'))['lines']
        self.names = ['band', 'shop', 'door', 'gallery']
        self.m, self.poly = {}, {}
        for n, z in zip(self.names, Z):
            m = np.zeros((180, 320), np.uint8)
            cv2.fillPoly(m, [(np.array(z['pts']) / 4).astype(np.int32)], 1)
            self.m[n] = m.astype(bool); self.poly[n] = np.array(z['pts'], np.float32)

    def rows(self, k, people):
        """people: [(pid, mask 180x320)] -> zone_rules_engine rows (pixel counts in full-frame units)"""
        out, boxes = [], []
        for pid, m in people:
            ys, xs = np.nonzero(m)
            boxes.append((xs.min() * 4, ys.min() * 4, xs.max() * 4 + 4, ys.max() * 4 + 4))
        for i, (pid, m) in enumerate(people):
            x1, y1, x2, y2 = boxes[i]
            ys, xs = np.nonzero(m); j = np.argmax(ys); fx, fy = int(xs[j] * 4 + 2), int(ys[j] * 4 + 3)
            zc = [int((m & self.m[z]).sum()) * 16 for z in self.names]
            h = y2 - y1
            L = (x1 - 5, y2 - .2 * h, x2 + 5, y2 + .5 * h)
            cov = 0.0
            for jj, (q, mm) in enumerate(people):
                if jj == i:
                    continue
                a = mm[max(0, int(L[1] / 4)):max(0, int(L[3] / 4)) + 1, max(0, int(L[0] / 4)):max(0, int(L[2] / 4)) + 1]
                if a.size:
                    cov = max(cov, float(a.mean()))
            foot = next((n for n in ('door', 'shop', 'band', 'gallery') if cv2.pointPolygonTest(self.poly[n], (float(fx), float(fy)), False) >= 0), 'none')
            out.append([k, str(pid), None, None, x1, y1, x2, y2, fx, fy, int(m.sum()) * 16] + zc + [round(cov, 3), foot])
        return out

# ---------------------------------------------------------------- the crop for the role (staff_masked.py)

MARGIN, GREY = 0.05, 128

def crop_masked(img, mask, box):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = MARGIN * (x2 - x1) + 1, MARGIN * (y2 - y1) + 1
    a, b = max(0, int(x1 - mx)), max(0, int(y1 - my))
    c, d = min(w, int(x2 + mx)), min(h, int(y2 + my))
    if c - a < 8 or d - b < 16:
        return None
    crop = img[b:d, a:c].copy()
    if mask is not None:
        crop[~mask[b:d, a:c]] = GREY
    return crop
