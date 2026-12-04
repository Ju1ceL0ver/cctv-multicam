"""The two ReID models every door event's views go through (role and visit IDs): TransReID ViT MSMT17 (clothes,
3840 = global + 4 local) and CSCI EVA02-L LTCC (body shape, 1024). Code and weights live in settings.EXT
(pytorch-reid-models/, csci/, weights/csci_ltcc_eva02_l_cloth_best.pth). Taken unchanged from track_emb.py (branch research)."""
import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np

import settings

E = Path(settings.EXT)


def teachers(dev='cuda'):
    """(embed(crops BGR) -> (clothes N x 3840, shape N x 1024), both L2-normalised) -- as teacher_emb.py."""
    import cv2
    import torch
    sys.path.insert(0, str(E / 'pytorch-reid-models')); cwd = os.getcwd(); os.chdir(E)
    from reid_models.modeling import build_reid_model
    tr = build_reid_model('vit_transreid', 'msmt17').to(dev).eval(); os.chdir(cwd)
    pkg = types.ModuleType('model'); pkg.__path__ = [str(E / 'csci' / 'model')]; sys.modules['model'] = pkg
    sys.path.insert(0, str(E / 'csci'))
    cspec = importlib.util.spec_from_file_location('csci_cfg', E / 'csci' / 'config' / 'defaults.py')
    cmod = importlib.util.module_from_spec(cspec); cspec.loader.exec_module(cmod)
    for name, f in (('csci_eva', 'eva_cloth_embed.py'), ('csci_ez', 'ez_eva_custom.py')):
        sp = importlib.util.spec_from_file_location(name, E / 'csci' / 'model' / f)
        mm = importlib.util.module_from_spec(sp); sys.modules[name] = mm; sp.loader.exec_module(mm)
    sd = torch.load(E / 'weights' / 'csci_ltcc_eva02_l_cloth_best.pth', map_location='cpu')
    sd = {k.replace('module.', ''): v for k, v in (sd.get('model', sd) if isinstance(sd, dict) else sd).items()}
    cfg = cmod._C.clone(); cfg.MODEL.EXTRA_DIM = int(sd['mlp.fc2.weight'].shape[0])
    cs = sys.modules['csci_ez'].eva02_img_extra_token(pretrained=False, config=cfg, num_classes=sd['head.weight'].shape[0],
                                                     cloth=sd['cloth_embed'].shape[0] if 'cloth_embed' in sd else 300, cloth_xishu=3, spatial_avg=None)
    cs.load_state_dict(sd, strict=False); cs = cs.to(dev).eval()
    half = str(dev).startswith('cuda')        # 09.10: on the processor (the live door's role) in float32
    if half:
        cs = cs.half()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)

    def embed(crops):
        with torch.no_grad():
            rgb = [c[:, :, ::-1] for c in crops]
            a = torch.stack([torch.from_numpy(np.ascontiguousarray(cv2.resize(c, (128, 256)))) for c in rgb]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            v1 = torch.cat([tr(a[k:k + 64], cam_label=torch.zeros(len(a[k:k + 64]), dtype=torch.long, device=dev)) for k in range(0, len(a), 64)])
            b = torch.stack([torch.from_numpy(np.ascontiguousarray(cv2.resize(c, (224, 224)))) for c in rgb]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            b = ((b - mean) / std)
            b = b.half() if half else b
            v2 = torch.cat([cs(b[k:k + 32]) for k in range(0, len(b), 32)]).float()
        n = lambda v: torch.nn.functional.normalize(v.float(), dim=1).cpu().numpy()
        return n(v1), n(v2)
    embed.models = (tr, cs)  # CPU ONNX export reuses the exact loaded teachers
    return embed
