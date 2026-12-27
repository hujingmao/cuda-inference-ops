import torch
def residual_add_reference(x,residual):
    return x+residual
def residual_rmsnorm_reference(x,residual,weight,eps=1e-5):
    z=residual_add_reference(x,residual)
    mean_squared=z.square().mean(dim=-1,keepdim=True)
    inv_rms=torch.rsqrt(mean_squared+eps)
    normalize=inv_rms*z
    y=normalize*weight
    return y
if __name__ == "__main__":
    x = torch.tensor([[1,2],[3,4]],dtype=torch.float32,device="cuda" )
    r = torch.tensor([[3,0],[1,2]],dtype=torch.float32,device="cuda")
    weight=torch.tensor([1,2],dtype=torch.float32,device="cuda")
    y=residual_rmsnorm_reference(x,r,weight)
    print(y)
    print(y.shape)