import rules as R, lab2 as L
bad = [(t, len(r), type(r).__name__) for t, v in L.ZF['tags'].items() for r in v['rows'] if len(r) <= R.TRU]
print(len(bad), bad[:3])
