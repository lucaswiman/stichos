"""Read or ablate concatenated EVA attention heads immediately before W_O."""
from contextlib import AbstractContextManager

import torch
from torch import nn
from torch.nn import functional as F


def attention_layers(model):
    layers=[(name,module) for name,module in model.named_modules()
            if name.endswith(".attn") and hasattr(module,"proj") and hasattr(module,"num_heads")]
    if len(layers)!=24 or any(m.num_heads!=16 or m.proj.in_features!=864 for _,m in layers):
        raise ValueError("Expected released DINOvol PS8 24-block, 16-head, 864-dimensional EVA transformer")
    for name,module in layers:
        if not isinstance(module.norm,nn.Identity):
            raise ValueError(f"{name}: pre-projection normalization mixes the interpretation of raw heads")
    return layers


def query_grid(tokens, grid, local_zyx, patch=8):
    """Trilinearly read measured coordinates from the token-centre lattice."""
    b,n,c=tokens.shape
    gz,gy,gx=grid
    if n!=gz*gy*gx:
        raise ValueError("Expected patch tokens only")
    physical=torch.as_tensor((gz*patch,gy*patch,gx*patch),device=tokens.device)
    xyz=(2*(local_zyx.float()+.5)/physical-1).flip(-1)
    features=tokens.transpose(1,2).reshape(b,c,gz,gy,gx).float()
    return F.grid_sample(features,xyz[:,None,None],mode="bilinear",padding_mode="border",
                         align_corners=False)[:,:,0,0].transpose(1,2)


class HeadHooks(AbstractContextManager):
    def __init__(self, model, grid, local_zyx=None, selected_layers=(), knockout=()):
        self.layers=attention_layers(model)
        self.grid=tuple(grid)
        self.coords=local_zyx
        self.selected=set(selected_layers)
        self.knockout=set(knockout)
        self.handles=[]
        self.values={}

    def __enter__(self):
        n=self.grid[0]*self.grid[1]*self.grid[2]
        for index,(_,attention) in enumerate(self.layers):
            ablated=[h for layer,h in self.knockout if layer==index]
            if index not in self.selected and not ablated:
                continue
            def hook(proj,args,index=index,ablated=tuple(ablated),prefix=attention.num_prefix_tokens):
                value=args[0]
                if value.shape[1]!=n+prefix:
                    raise ValueError(f"Unexpected token grid or prefix length at layer {index}")
                if index in self.selected:
                    points=query_grid(value[:,prefix:],self.grid,self.coords)
                    self.values[index]=points.reshape(*points.shape[:2],16,54).detach()
                if ablated:
                    transformed=value.clone().view(*value.shape[:2],16,54)
                    transformed[:,:,ablated,:]=0
                    return (transformed.flatten(2),)
                return None
            self.handles.append(attention.proj.register_forward_pre_hook(hook))
        return self

    def __exit__(self,*exc):
        for handle in self.handles:handle.remove()
        self.handles.clear()
        return False
