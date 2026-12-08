"""Where each video's files are.

P[stem] -> dict(slp=..., mp4=..., dev=..., devmp4=..., root=..., folder=...)
  slp/mp4   : copies staged into the cloud workspace (/mnt/user-data/uploads/...)
  dev/devmp4: paths on Lena's computer (the proofread .slp is written next to the mp4)

New videos: stage <stem>.tracks.slp and <stem>.mp4 (device_stage_files), then
    python3 register.py /Users/cochral/Desktop/SLAEP/<root>/<folder> <stem> [<stem> ...]
which records the device folder in videos.json.
"""
import os, glob, json
U = '/mnt/user-data/uploads'
HERE = os.path.dirname(os.path.abspath(__file__))
REG = os.path.join(HERE, 'videos.json')


def _load_reg():
    return json.load(open(REG)) if os.path.exists(REG) else {}


class _Paths(dict):
    def __missing__(self, st):
        reg = _load_reg()
        if st not in reg:
            raise KeyError(f'{st}: not registered - run register.py <device folder> {st}')
        devdir = reg[st]
        hits = glob.glob(f'{U}/**/{st}.tracks.slp', recursive=True)
        if not hits:
            raise KeyError(f'{st}: stage {devdir}/{st}.tracks.slp and {st}.mp4 into the workspace first')
        d = os.path.dirname(sorted(hits, key=len)[0])
        parts = devdir.rstrip('/').split('/')
        v = dict(root=parts[-2], folder=parts[-1], slp=f'{d}/{st}.tracks.slp', mp4=f'{d}/{st}.mp4',
                 dev=f'{devdir}/{st}.tracks.proofread.slp', devmp4=f'{devdir}/{st}.mp4')
        self[st] = v
        return v


P = _Paths()
