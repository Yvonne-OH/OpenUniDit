"""Beijing deadline allowance including warmup, allocation, parity and teardown."""
from math import ceil
# Conservative seconds/update based on the latest replay. Allow a slower original.
SEC=(1.85,2.10,4.40,10.35)
# At 2048 use the round-five ABBA winner, require a new 24-step safety probe
# and then remeasure that control in each new ABBA instead of repeating the old pair.
RECHECK=(True,True,True,False)
def estimate(anchors):
    total=0
    windows=0
    for k,cost in enumerate(SEC):
        winner=anchors[str(k)][-1]
        if winner not in ('ref','overlap'):raise ValueError('unknown winner')
        short=2+int(winner=='overlap')
        long=8+4*int(winner=='overlap' and RECHECK[k])
        if k==2 and winner=='ref':
            short+=2
            long+=4
        total+=(36*short+60*long)*cost
        windows+=short+long
    return windows,ceil(total+windows*6+1320)
