"""Identity ground truth for clip c103700 (2026-09-17 10:37:00, 570 s), read by eye from sheet_00..04.
W blonde woman, yellow bag | M man, black puffer (W's companion) | O1 older man, grey jacket |
S1 staff: big man, light-blue shirt (desk + consulting) | G, G2..G13 passers-by in the mall gallery.
'?' = the box holds two people at once (the couple stand pressed together) -> left out of scoring."""
import json, os
PIECES = {
 0: 'S1', 1: 'W', 2: 'M', 3: 'M', 4: 'M', 5: 'G', 6: '?', 7: 'G', 8: '?', 9: 'W', 10: 'M', 11: '?', 12: '?', 13: '?',
 14: 'W', 15: 'M', 16: 'W', 17: 'W', 18: 'W', 19: 'W', 20: 'W', 21: 'W', 22: 'W', 23: 'O1', 24: 'W',
 25: 'O1', 26: 'W', 27: 'M', 28: '?', 29: 'W', 30: 'W', 31: 'G2', 32: 'G2', 33: 'G', 34: 'M', 35: 'M', 36: 'G', 37: 'W',
 38: '?', 39: 'W', 40: 'G3', 41: 'M', 42: 'G3', 43: 'W', 44: 'G4', 45: 'G4', 46: 'W', 47: 'W', 48: 'W', 49: 'G5',
 50: 'G5', 51: 'G5', 52: 'M', 53: 'M', 54: '?', 55: '?', 56: 'M', 57: '?', 58: 'G6', 59: '?', 60: 'M', 61: '?', 62: 'G6',
 63: 'W', 64: 'G7', 65: 'M', 66: 'W', 67: 'G7', 68: '?', 69: 'G8', 70: 'G9', 71: 'G10', 72: 'G10', 73: 'W', 74: 'M',
 75: 'G11', 76: 'G8', 77: 'G9', 78: 'M', 79: 'G10', 80: 'W', 81: 'W', 82: 'G11', 83: 'W', 84: 'W', 85: 'S1', 86: 'S1',
 87: 'W', 88: 'M', 89: 'S1', 90: 'W', 91: 'W', 92: 'M', 93: 'S1', 94: 'W', 95: 'S1', 96: 'W', 97: 'S1', 98: 'S1', 99: 'W',
 100: 'S1', 101: 'W', 102: 'S1', 103: 'M', 104: 'W', 105: 'W', 106: 'S1', 107: 'W', 108: '?', 109: 'G12', 110: 'G13',
 111: 'G13', 112: 'M', 113: 'M', 114: 'W', 115: 'M', 116: 'W', 117: 'W', 118: 'W', 119: 'W', 120: 'W', 121: 'S1', 122: 'S1'}
ROOT = os.path.dirname(os.path.abspath(__file__))
d = os.path.join(ROOT, 'data', 'raw_clips', 'c103700')
pieces = json.load(open(os.path.join(d, 'pieces_yolo26x-seg.json')))
assert len(pieces) == len(PIECES), (len(pieces), len(PIECES))
gt = {'cam1': {}, 'cam2': {}}
for p in pieces:
    lab = PIECES[p['piece']]
    if lab == '?':
        continue
    for di in p['dets']:
        gt[p['cam']][str(di)] = lab
json.dump(gt, open(os.path.join(d, 'gt_identity_yolo26x-seg.json'), 'w'))
print({c: len(v) for c, v in gt.items()})
