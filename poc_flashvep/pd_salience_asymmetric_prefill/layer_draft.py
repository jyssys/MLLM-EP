"""A layer-resumable small-model scorer; no draft KV is passed to the target."""
import torch
import torch.nn.functional as F

from .model import AttnPlan, ceil_page


class DraftJob:
    def __init__(self,m,prompt,look,cache=None):
        self.m,self.prompt,self.look=m,prompt,look
        self.n=len(prompt)
        if not 1<=look<=8 or self.n+look>m.max_context:
            raise ValueError("Unsupported lookahead geometry.")
        self.cache=m.allocate(self.n+look) if cache is None else cache
        if self.cache.device!=m.device or self.cache.shape[2]<self.n+look:
            raise ValueError("Invalid reserved draft cache.")
        self.plan=AttnPlan.packed([self.n],m.device)
        self.x,self.rope,self.rows=m.inputs(prompt,list(range(self.n)))
        self.cursor,self.work,self.step_cursor=0,0,0
        self.phase="prompt"
        self.top_scores=[]
        self.look_ids=[]
        self.maximum=None
        self.next_id=None
        self.finished=None

    @staticmethod
    def bytes_for(m,n,look):
        kv=ceil_page(n+look)*len(m.layers)*4*m.hk*m.dh
        # Actual persistent tensors plus conservative per-layer scratch headroom.
        return kv + n*(m.hidden*16 + (m.hq+2*m.hk)*m.dh*8) + 64*2**20

    def look_layer(self,i):
        m=self.m
        layer=m.layers[i]
        q,k,v=m.qkv(layer,self.x,self.rope)
        pos=self.n+self.step_cursor
        self.cache[i,0,pos:pos+1].copy_(k)
        self.cache[i,1,pos:pos+1].copy_(v)
        q=q[0].reshape(m.hk,m.hq//m.hk,m.dh)
        keys=self.cache[i,0,:pos+1].permute(1,2,0)
        vals=self.cache[i,1,:pos+1].permute(1,0,2)
        scores=(torch.bmm(q,keys)*m.dh**-.5).softmax(-1,dtype=torch.float32)
        top=scores[:,:,:self.n].amax(dim=(0,1))
        self.maximum=top if self.maximum is None else torch.maximum(self.maximum,top)
        attn=torch.bmm(scores.to(vals.dtype),vals).reshape(1,-1)
        self.x=m.ff(i,layer,self.x+layer.self_attn.o_proj(attn))

    def step(self,count):
        m=self.m
        if self.finished is not None:
            raise ValueError("Cannot step a retired draft.")
        end=min(len(m.layers),self.cursor+count)
        for i in range(self.cursor,end):
            if self.phase=="prompt":
                self.x,_,_=m.layer(i,self.x,self.rope,self.plan,self.cache[i],self.rows)
            else:
                self.look_layer(i)
        self.work+=end-self.cursor
        self.cursor=end
        if self.cursor<len(m.layers):
            return False
        if self.phase=="look":
            self.top_scores.append(self.maximum)
            self.step_cursor+=1
            self.maximum=None
            if self.step_cursor==self.look:
                raw=torch.stack(self.top_scores).mean(0)[None,None,:]
                self.finished=F.avg_pool1d(raw,13,stride=1,padding=6,count_include_pad=False).flatten()
                return True
        self.next_id=int(m.logits(self.x).argmax().item())
        self.look_ids.append(self.next_id)
        self.x,self.rope,self.rows=m.inputs([self.next_id],[self.n+self.step_cursor])
        self.phase="look"
        self.cursor=0
        return False

    def result(self):
        if self.finished is None:
            raise ValueError("Cannot publish partial salience scores.")
        return self.finished.tolist()
