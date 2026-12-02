"""The models pack: every file the live system reads but git does not hold, in one zip for a new machine.

  python tools/models_pack.py [OUT.zip]        (on a machine where the system runs; default <home>/cctv-models-<version>.zip)

Inside the zip (unpack it into the folder that holds docker compose's volumes/, or see docs/SETUP.md for Windows):
  data/...      -> volumes/data/      the door model (doorseg_c), the role model, the owner's door zones and labelled
                                      zone rows, the empty hall
  models/...    -> volumes/models/    yolo26s-seg.pt (the door network's base), yolo26x-seg.pt, ext/ (ReID code + weights)
  MANIFEST.json                       size and sha256 of every file"""
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'multicam'))
import settings  # noqa: E402

DATA = Path(settings.DATA)
DOOR_MODEL = Path(os.environ.get('CCTV_DOOR_MODEL') or
                  DATA / 'quality_backups/doorseg_c_kaggle_final_20261010/step14604_ce9b0a8498d3.pt')


def backgrounds():
    """The exact frames the door averages into its empty hall when the day has none of its own (door_model.background)."""
    fs = sorted((DATA / 'seg_datasets' / 'backgrounds').glob('*_cam1_*.jpg'))
    return fs[:: max(1, len(fs) // 9)]


def zone_feats():
    """the owner's labelled zone rows the door's side classifier learns from at start"""
    for p in (DATA / 'door_v2' / 'zone_feats.json.gz', Path(settings.ROOT) / 'zone_lab' / 'zone_feats.json.gz'):
        if p.exists():
            return p
    return DATA / 'door_v2' / 'zone_feats.json.gz'


def files():
    out = [(DOOR_MODEL, 'data/' + DOOR_MODEL.relative_to(DATA).as_posix()),
           (DATA / 'staff' / 'current_role.pkl', 'data/staff/current_role.pkl'),
           (DATA / 'door_v2' / 'door_lines_owner.json', 'data/door_v2/door_lines_owner.json'),
           (zone_feats(), 'data/door_v2/zone_feats.json.gz')]
    out += [(f, 'data/seg_datasets/backgrounds/' + f.name) for f in backgrounds()]
    for name in ('yolo26s-seg.pt', 'yolo26x-seg.pt'):
        for p in (Path(settings.MODELS) / name, Path(settings.ROOT) / name):
            if p.exists():
                out.append((p, 'models/' + name))
                break
    ext = Path(settings.EXT)
    for sub in ('pytorch-reid-models', 'csci', 'model_weights', 'weights'):
        for p in sorted((ext / sub).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts:
                out.append((p, 'models/ext/' + p.relative_to(ext).as_posix()))
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main(out=None):
    out = Path(out or Path(settings.HOME) / ('cctv-models-%s.zip' % settings.VERSION))
    items = files()
    missing = [str(p) for p, _ in items if not p.exists()]
    if missing:
        raise SystemExit('missing: %s' % missing)
    manifest = {'version': settings.VERSION, 'files': {}}
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
        for p, arc in items:
            z.write(p, arc)
            manifest['files'][arc] = {'bytes': p.stat().st_size, 'sha256': sha256(p)}
        z.writestr('MANIFEST.json', json.dumps(manifest, indent=1))
    print('%s: %d files, %.2f GB' % (out, len(items), out.stat().st_size / 2**30))


if __name__ == '__main__':
    main(*sys.argv[1:2])
