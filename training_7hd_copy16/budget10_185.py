"""Bound the full replay; all durations are elapsed seconds since start."""
from math import ceil
from budget6_185 import SEC
STEPS=tuple(36*(5+int(k in (1,2)))+4*60 for k in range(4))
WINDOWS=4*9+2
ROUND_SECONDS=ceil(sum(n*t for n,t in zip(STEPS,SEC,strict=True))+WINDOWS*6+1320)
if ROUND_SECONDS+900>=14400:raise RuntimeError('outside platform timeout reserve')
def controls(last):
    if type(last)!=int or last not in (0,3):raise ValueError('2048 projection')
    return {'0':[2,6,1,'remat',6,0,False,False,'overlap',False],
            '1':[2,8,2,'tail',8,0,False,False,'overlap',True],
            '2':[1,7,2,'remat',7,0,False,False,'overlap',True],
            '3':[1,24,2,'tail',24,last,True,False,'overlap',False]}
def estimate(anchors):
    if anchors!=controls(anchors['3'][5]):raise ValueError('unexpected controls')
    return WINDOWS,ROUND_SECONDS
