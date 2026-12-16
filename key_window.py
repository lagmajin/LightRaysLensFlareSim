"""Bound the number of full-resolution ghost keys awaiting compositing."""
from collections import OrderedDict


class KeyWindow:
    """One forward pass, including two keys of look-back across shutters.

    Use a caller-owned executor. Submit only a few keys in advance so the
    executor's result queue cannot accumulate a full shot of images.
    """
    def __init__(self,executor,load,jobs,ahead=4):
        if not jobs or ahead<1:
            raise ValueError('Expected a nonempty sequence and positive prefetch')
        self._executor=executor
        self._load=load
        self._jobs=jobs
        self._ahead=ahead
        self._pending=OrderedDict()
        self._next=0
        self._last=-1
        self.peak=0
        self._submit(ahead-1)

    def _submit(self,through):
        while self._next<=through and self._next<len(self._jobs):
            i=self._next
            self._pending[i]=self._executor.submit(self._load,self._jobs[i])
            self._next+=1
        self.peak=max(self.peak,len(self._pending))

    def __getitem__(self,index):
        if not 0<=index<len(self._jobs):
            raise IndexError(index)
        if index<self._last-2 or index>self._last+1:
            raise ValueError('Key window requires sequential access with at most two keys of look-back')
        self._last=max(self._last,index)
        while self._pending and next(iter(self._pending))<self._last-2:
            self._pending.popitem(last=False)
        self._submit(self._last+self._ahead)
        return self._pending[index].result()
