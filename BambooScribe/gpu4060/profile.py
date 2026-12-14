"""Fast path for the locked selected_svm columns 0,1. Only label-positive training components."""
import numpy as np
from scipy.linalg import solve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def profiles(blocks, keep, pairs, targets):
    """Same linear ridge as StyleProfile, solve on the smaller of features and anchors."""
    a,b,y=pairs
    active=keep[a]&keep[b]
    positive=active & (y==1)
    n=len(keep)
    edges=coo_matrix((y[positive],(a[positive],b[positive])),shape=(n,n))
    _,group=connected_components(edges,directed=False)
    if not np.array_equal(group[a[active]]==group[b[active]],y[active]):
        raise ValueError("Inconsistent pair labels")
    anchors=np.flatnonzero(np.bincount(group)[group]>=2)
    if not len(anchors):
        raise ValueError('No positive anchors')
    _,labels=np.unique(group[anchors],return_inverse=True)
    response=np.eye(int(labels.max())+1)[labels]
    ids=np.r_[anchors,targets]
    design=np.column_stack([normalize(x[ids]-x[keep].mean(axis=0)) for x in blocks])/np.sqrt(len(blocks))
    x=design[:len(anchors)]
    if len(x)>x.shape[1]:
        gram=x.T@x
        gram.flat[::len(gram)+1]+=2
        projection=solve(gram,x.T@response,assume_a='pos')
    else:
        gram=x@x.T
        gram.flat[::len(gram)+1]+=2
        projection=x.T@solve(gram,response,assume_a='pos')
    return normalize(np.maximum(design[len(anchors):]@projection,0))


def compare(z,a,b):
    left,right=z[a],z[b]
    dot=(left*right).sum(axis=1)
    overlap=np.minimum(left,right).sum(axis=1)/np.maximum(np.maximum(left,right).sum(axis=1),1e-9)
    return np.column_stack([dot,overlap])


def fit_scores(blocks,train,valid,test,train_indices):
    """Hold both training endpoints out of every supervised transform, just as in style_model."""
    n=len(blocks[0])
    fold=np.full(n,-1,dtype=int)
    fold[train_indices]=np.random.default_rng(64037).permutation(len(train_indices))%5
    a,b,y=train
    values=np.full((len(a),2),np.nan)
    with threadpool_limits(limits=4):
        for i in range(5):
            for j in range(i,5):
                selected=(np.minimum(fold[a],fold[b])==i)&(np.maximum(fold[a],fold[b])==j)
                if not selected.any():
                    continue
                keep=(fold>=0)&(fold!=i)&(fold!=j)
                ids,ab=np.unique(np.r_[a[selected],b[selected]],return_inverse=True)
                z=profiles(blocks,keep,train,ids)
                values[selected]=compare(z,*ab.reshape(2,-1))
            print('SVM cross-fit',i+1,'/ 5',flush=True)
        svm=make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf',gamma='scale')).fit(values,y)
        z=profiles(blocks,fold>=0,train,np.arange(n))
        return [svm.decision_function(compare(z,a,b)) for a,b,_ in (valid,test)]
