"""Tensor shared by the comparison between a classic SVM and BiGRU."""
from features import *
def reduced(F,m=10,sub=.8):
    x=F[:,:,:m].copy()
    x[:,:,0]-=x[:,:,0].mean(axis=1,keepdims=True)
    x-=sub*x.mean(axis=1,keepdims=True)
    x[:,:,0]*=.55
    x*=np.linspace(.85,1.55,m,dtype='f')
    x=gaussian_filter1d(x,.8,axis=1)
    return x/np.maximum(np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True)),1e-6)
