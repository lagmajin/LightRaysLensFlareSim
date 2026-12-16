"""Allocate the same ray budget using calibrated fourth differences."""
import json
from pathlib import Path
import numpy as np

from canal import N,camera

MAX_GAP=5


def allocate(importance,budget,guard=False):
    """Minimize a separable proxy, then refine using actual cubic stencils."""
    score=np.asarray(importance,dtype=float)
    n=len(score)
    if (score.ndim!=1 or not np.isfinite(score).all() or np.any(score<0)
        or not 4<=budget<=n or (budget-1)*MAX_GAP<n-1):
        raise ValueError('Invalid temporal score or infeasible sample count')
    costs=np.full((MAX_GAP+1,n),np.inf)
    for h in range(1,MAX_GAP+1):
        costs[h,h:]=0.
        for k in range(1,h):
            costs[h,h:]+=score[k:n-h+k]*(k*(h-k)*(k+2)*(h-k+2))**2
    if guard:
        # The first and last intervals only have a one-sided cubic stencil.
        for h in range(3,MAX_GAP+1):
            costs[h,h]=costs[h,-1]=np.inf
    table=np.full((budget,n),np.inf)
    table[0,0]=0
    back=np.zeros((budget,n),int)
    for count in range(1,budget):
        choices=np.stack([np.roll(table[count-1],h)+costs[h] for h in range(1,MAX_GAP+1)])
        back[count]=choices.argmin(axis=0)+1
        table[count]=choices.min(axis=0)
    if not np.isfinite(table[-1,-1]):
        raise ValueError('Infeasible endpoint constraint')
    nodes=[n-1]
    for count in range(budget-1,0,-1):
        nodes.append(nodes[-1]-int(back[count,nodes[-1]]))
    nodes.reverse()

    def cost(i):
        # Interpolation remainder on [nodes[i],nodes[i+1]] and its first difference.
        left=min(max(0,i-1),budget-4)
        a,b,c,d=nodes[left:left+4]
        last=total=0.
        for t in range(nodes[i]+1,nodes[i+1]+1):
            r=(t-a)*(t-b)*(t-c)*(t-d)
            total+=score[t]*(r*r+.5*(r-last)**2)
            last=r
        return total

    for sweep in range(3):
        for j in (range(1,budget-1) if sweep%2==0 else range(budget-2,0,-1)):
            # At either end the first/last stencil serves an extra interval.
            region=range(0 if j<=3 else j-2,budget-1 if j>=budget-4 else j+2)
            old=best=nodes[j]
            loss=sum(map(cost,region))
            for x in (old-1,old+1):
                if guard and ((j==1 and x>2) or (j==budget-2 and n-1-x>2)):
                    continue
                if 1<=x-nodes[j-1]<=MAX_GAP and 1<=nodes[j+1]-x<=MAX_GAP:
                    nodes[j]=x
                    candidate=sum(map(cost,region))
                    if candidate<loss:
                        best,loss=x,candidate
            nodes[j]=best
    return np.array(nodes)


def adaptive_nodes(latitude,budget,guard=True):
    calibration=json.loads(Path(__file__).with_name('lod_scores.json').read_text())
    depth=np.array([camera(i,latitude)[3] for i in range(N)])
    return allocate(np.asarray(calibration)*depth**2,budget,guard)
