"""Overlay independently documented correction factors on outcome labels only.

Never change screen masks, timing, discovery/ranking inputs, trading limits or volumes.
Save compact amended sufficient statistics for consistent post-audit comparisons.
"""
from core import np,OUT,summary,HORIZONS
from matrix import Matrix,features,C
from outcomes import Book


def main():
    q=Matrix()
    b=Book(q.m,revised=True)
    flags=np.load(OUT/"membership.npy",mmap_mode="r")
    changed=[];updated=[];counts=np.zeros(4,dtype=int)
    ref=np.load(OUT/"revised_market.npy")
    for t in sorted(b.changes):
        x=b.day(t)
        orig=b.obs[b.edges[t]:b.edges[t+1]]
        diff=(np.nan_to_num(x["ratio"])!=np.nan_to_num(orig["ratio"]))
        if not diff.any():continue
        counts+=diff.sum(0)
        mark=features(x["ratio"],x["bin"])
        active=np.unpackbits(flags[b.edges[t]:b.edges[t+1]],count=len(q.keys),axis=1,bitorder="little")
        matrix=active.T.astype(float)@mark.reshape(len(x),-1)
        matrix=matrix.reshape(q.x[t].shape)
        np.testing.assert_array_equal(matrix[:,:,0],q.x[t,:,:,0])
        np.testing.assert_allclose(matrix[0,:,C["net"]]/matrix[0,:,0],ref[t],rtol=0,atol=1e-11)
        changed.append(t);updated.append(matrix)
    np.savez(OUT/"reviewed_delta.npz",days=np.array(changed),updated=np.stack(updated))
    checks=dict(market_days=len(changed),changed_labels=counts.tolist(),horizons=HORIZONS)
    summary("repricing",checks)
    print(checks,flush=True)


if __name__=="__main__":main()
