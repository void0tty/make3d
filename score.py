"""Outline overlap between a mesh and its picture, searching the camera angle."""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes
N=160
def fit(m):
    y,x=np.nonzero(m); im=Image.fromarray(m[y.min():y.max()+1,x.min():x.max()+1]); k=(N-8)/max(im.size)
    im=im.resize([max(1,round(v*k)) for v in im.size]); o=Image.new("1",(N,N)); o.paste(im,((N-im.width)//2,(N-im.height)//2)); return np.asarray(o)
def outline(p):
    p=p-p.min(0); p=p/p.max()*(N-9); m=np.zeros((N,N),bool); q=(p+4).astype(int); m[N-1-q[:,1],q[:,0]]=True
    return fit(binary_closing(m,iterations=1))
def score(mesh,subject):
    a=fit(np.asarray(subject)[...,3]>128); v=np.asarray(mesh.sample(150000)); best=(0,0,0)
    def at(az,el):
        A,E=np.radians([az,el]); x=v[:,0]*np.cos(A)-v[:,2]*np.sin(A); z=v[:,0]*np.sin(A)+v[:,2]*np.cos(A)
        b=outline(np.stack([x,v[:,1]*np.cos(E)-z*np.sin(E)],1)); return (a&b).sum()/(a|b).sum()
    for az in range(-90,91,10):
        for el in range(-10,41,10): best=max(best,(at(az,el),az,el))
    _,a0,e0=best
    for az in range(a0-8,a0+9,2):
        for el in range(e0-8,e0+9,4): best=max(best,(at(az,el),az,el))
    return best
