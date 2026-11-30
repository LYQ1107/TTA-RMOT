"""Read phrase-to-image attention from normalized Q/K without altering the teacher forward."""
from __future__ import annotations

import numpy as np
import torch


def region_weights(boxes,h,w):
    """Area-weighted mean over normalized xyxy boxes on a merged raster grid."""
    b=np.clip(np.asarray(boxes,float),0.,1.)
    x=np.arange(w);y=np.arange(h)
    dx=(np.minimum(b[:,2,None]*w,x+1)-np.maximum(b[:,0,None]*w,x)).clip(0.)
    dy=(np.minimum(b[:,3,None]*h,y+1)-np.maximum(b[:,1,None]*h,y)).clip(0.)
    areas=(dy[:,:,None]*dx[:,None,:]).reshape(len(b),h*w)
    if np.any(areas.sum(1)==0):raise ValueError('zero visible area in a proposed candidate')
    return (areas/areas.sum(1,keepdims=True)).astype('float32')


class PhraseAttention:
    def __init__(self, backend):
        self.backend=backend
        model=backend.model
        self.layers=model.model.language_model.layers
        self.merge=model.config.vision_config.spatial_merge_size
        self.image_token=model.config.image_token_id
        self.handles=[model.register_forward_pre_hook(self.inputs,with_kwargs=True)]
        self.raw={}
        def cache(key):
            def save(module,args,output):
                self.raw[key]=output
            return save
        for j,layer in enumerate(self.layers):
            a=layer.self_attn
            self.handles.extend([a.q_norm.register_forward_hook(cache((j,'q'))),a.k_norm.register_forward_hook(cache((j,'k'))),
                                 a.register_forward_hook(self.after_layer,with_kwargs=True)])
        self.slots={}

    def start(self,phrases,boxes,images_per_sample=None):
        self.image_counts=images_per_sample or [1]*len(phrases)
        self.phrases=phrases
        self.boxes=boxes
        self.slots={}

    def inputs(self,model,args,kwargs):
        codes=kwargs['input_ids'];device=codes.device
        grids=kwargs['image_grid_thw'].detach().cpu().numpy()
        tokenized=codes.detach().cpu().tolist()
        images=[];texts=[];weights=[]
        first_grids=np.cumsum([0,*self.image_counts[:-1]])
        assert int(sum(self.image_counts))==len(grids)
        for i,(ids,query,bb) in enumerate(zip(tokenized,self.phrases,self.boxes,strict=True)):
            vi=[k for k,x in enumerate(ids) if x==self.image_token]
            times,height,width=map(int,grids[first_grids[i]])
            h,w=height//self.merge,width//self.merge
            assert times==1 and len(vi)>=h*w
            if self.image_counts[i]>1:
                # The prefix expression ends before the first token of the next image.
                ids=ids[:vi[h*w]]
            else:
                assert len(vi)==h*w
            vi=vi[:h*w]
            assert vi[-1]-vi[0]+1==h*w
            hits=set()
            for phrase in (query,' '+query):
                seq=self.backend.processor.tokenizer.encode(phrase,add_special_tokens=False)
                for start in range(vi[-1]+1,len(ids)-len(seq)+1):
                    if ids[start:start+len(seq)]==seq:hits.add((start,len(seq)))
            if not hits:
                # Some BPE tokens span both final punctuation in the query and the
                # prompt question mark. Use character offsets from the actual text.
                prefix='In this image, can you see '
                prompt=prefix+query+'? Answer Yes or No.'
                enc=self.backend.processor.tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True)
                positions=[j for j,(a,b) in enumerate(enc['offset_mapping']) if a<len(prefix)+len(query) and b>len(prefix)]
                first,last=positions[0],positions[-1]
                left=max(0,first-2)
                pattern=enc['input_ids'][left:last+4]
                for j in range(vi[-1]+1,len(ids)-len(pattern)+1):
                    if ids[j:j+len(pattern)]==pattern:hits.add((j+first-left,last-first+1))
            if len(hits)!=1:raise ValueError(f'non-unique expression span for {query!r}: {hits}')
            start,length=hits.pop()
            texts.append(list(range(start,start+length)));images.append(vi)
            weights.append(region_weights(bb,h,w))
        def padded(rows):
            n=max(map(len,rows));m=np.zeros((len(rows),n),dtype=int);ok=np.zeros_like(m,dtype=bool)
            for i,row in enumerate(rows):m[i,:len(row)]=row;ok[i,:len(row)]=True
            return torch.as_tensor(m,device=device),torch.as_tensor(ok,device=device)
        self.qpos,self.qvalid=padded(texts);self.kpos,self.kvalid=padded(images)
        self.batch=torch.arange(len(images),device=device)[:,None]
        area=np.zeros((len(images),max(map(len,self.boxes)),self.kpos.shape[1]),dtype='float32')
        for i,a in enumerate(weights):area[i,:len(a),:a.shape[1]]=a
        self.area=torch.as_tensor(area,device=device)
        self.lengths=[len(bb) for bb in self.boxes]

    def after_layer(self,module,args,kwargs,output):
        j=module.layer_idx
        cos,sin=kwargs['position_embeddings']
        def get(label,idx):
            x=self.raw.pop((j,label))[self.batch,idx]
            c=cos[self.batch,idx][:,:,None,:];s=sin[self.batch,idx][:,:,None,:]
            a,b=x.chunk(2,dim=-1)
            return (x*c+torch.cat((-b,a),dim=-1)*s).transpose(1,2)
        q=get('q',self.qpos);k=get('k',self.kpos)
        k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
        logits=(q.float()@k.float().transpose(-1,-2))*module.scaling
        logits.masked_fill_(~self.kvalid[:,None,None,:],-torch.inf)
        by_token=logits.softmax(-1)
        by_image=(by_token*self.qvalid[:,None,:,None]).sum(2)/self.qvalid.sum(1)[:,None,None]
        density=(by_image@self.area.transpose(1,2))*self.kvalid.sum(1)[:,None,None]
        self.slots[j]=density

    def finish(self):
        assert len(self.slots)==len(self.layers) and not self.raw
        matrix=torch.cat([self.slots[j] for j in range(len(self.layers))],dim=1).detach().cpu().numpy()
        self.slots={}
        return [matrix[i,:,:n].copy() for i,n in enumerate(self.lengths)]

    def close(self):
        for h in self.handles:h.remove()

