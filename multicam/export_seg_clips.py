"""Training set for the small segmenter, from the teacher's own masks on the clips.

The big model (yolo26x-seg @1536) has already run over every clip; its outlines are
stored per detection. Here they become an Ultralytics segmentation dataset: frames are
sampled across the whole day, and the split is by CLIP AND CAMERA, so the validation
frames come from footage the training frames never saw (the same person minutes apart
on the same camera is nearly the same picture).

usage: export_seg_clips.py OUT_DIR [every_n_frames]"""
import sys, os, json, cv2, numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, ROOT)
from datetime import datetime
from clipdata import load
from rawsource import Stream, FPS

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join('data', 'seg_dataset_v2')
EVERY = int(sys.argv[2]) if len(sys.argv) > 2 else 25          # one frame per second
VAL_CLIPS = {'c183400'}                                         # held out entirely
EMPTY_SHARE = 0.08
CLIPS = ['c103700', 'c155236', 'c171400', 'c183400']


def polygons_of(clip, tag='yolo26x-seg'):
    p = os.path.join('data', 'raw_clips', clip, 'polys_%s.npz' % tag)
    z = dict(np.load(p))
    return {c: (z[c + '_pts'], z[c + '_off']) for c in ('cam1', 'cam2')}


def main():
    for split in ('train', 'val'):
        for sub in ('images', 'labels'):
            os.makedirs(os.path.join(OUT, sub, split), exist_ok=True)
    stats = {'train': 0, 'val': 0, 'objects': 0, 'empty': 0}
    for clip in CLIPS:
        dets, feats, meta, _ = load(clip, apply_sync=False)
        polys = polygons_of(clip)
        split = 'val' if clip in VAL_CLIPS else 'train'
        for cam in ('cam1', 'cam2'):
            d = dets[cam]
            frame_of = np.round(d[:, 0] * FPS).astype(int)
            by_frame = {}
            for i, f in enumerate(frame_of):
                by_frame.setdefault(int(f), []).append(i)
            s = Stream(cam, meta['day']); s.seek(datetime.fromisoformat(meta['start']))
            n = int(meta['frames'])
            for k in range(n):
                t, fr = s.read()
                if fr is None:
                    break
                if k % EVERY:
                    continue
                idx = by_frame.get(k, [])
                if not idx and stats['empty'] > EMPTY_SHARE * (stats['train'] + stats['val'] + 1):
                    continue
                h, w = fr.shape[:2]
                lines = []
                pts, off = polys[cam]
                for i in idx:
                    a, b = off[i], off[i + 1]
                    if b - a < 3:
                        continue
                    q = pts[a:b]
                    q = np.c_[np.clip(q[:, 0] / w, 0, 1), np.clip(q[:, 1] / h, 0, 1)]
                    lines.append('0 ' + ' '.join('%.5f %.5f' % (x, y) for x, y in q))
                name = '%s_%s_%06d' % (clip, cam, k)
                cv2.imwrite(os.path.join(OUT, 'images', split, name + '.jpg'), fr, [cv2.IMWRITE_JPEG_QUALITY, 88])
                open(os.path.join(OUT, 'labels', split, name + '.txt'), 'w').write('\n'.join(lines) + ('\n' if lines else ''))
                stats[split] += 1
                stats['objects'] += len(lines)
                if not lines:
                    stats['empty'] += 1
            print('%s %s: %s' % (clip, cam, stats), flush=True)
    import yaml
    yaml.safe_dump({'path': os.path.abspath(OUT), 'train': 'images/train', 'val': 'images/val',
                    'names': {0: 'person'}}, open(os.path.join(OUT, 'data.yaml'), 'w'), sort_keys=False)
    print('DATASET', stats, flush=True)


if __name__ == '__main__':
    main()
