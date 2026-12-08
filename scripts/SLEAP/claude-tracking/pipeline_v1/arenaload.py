import json, glob
class _A(dict):
    def __missing__(self,k): return json.load(open(f'/home/claude/oct13/{k}_arena.json'))
def load(): return _A()
