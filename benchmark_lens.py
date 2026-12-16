"""CPU time for the same 15 double-reflection paths with/without shared state."""
from statistics import median
from time import process_time

from lens import PAIRS, trace


def measure(shared):
    start = process_time()
    for nm in (445,535,625):
        cache = {} if shared else None
        for pair in PAIRS:
            trace((-.28,-.17),pair,nm,65536,11,7,12,.65,_cache=cache)
    return process_time()-start


if __name__ == '__main__':
    timings = {True:[],False:[]}
    for i in range(5):
        for shared in ((True,False) if i%2==0 else (False,True)):
            timings[shared].append(measure(shared))
    serial,shared = [median(timings[k]) for k in (False,True)]
    print(f'Trace CPU time, median of five: {serial:.3f}s -> {shared:.3f}s ({serial/shared:.2f}x)')
