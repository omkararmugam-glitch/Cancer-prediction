import timm,torch,torch.nn as nn,torch.nn.functional as F
class Finder(nn.Module):
    """EfficientNet-B0 encoder with a small U-Net decoder: one lump-probability map at 1/2 resolution."""
    def __init__(s,weights=None):
        super().__init__()
        s.enc=timm.create_model('efficientnet_b0',features_only=True)
        if weights: print(s.enc.load_state_dict(torch.load(weights,map_location='cpu'),strict=False).missing_keys)
        ch=s.enc.feature_info.channels(); d=[96,64,48,32]; c=ch[-1]; s.up=nn.ModuleList()
        for skip,o in zip(ch[-2::-1],d):
            s.up.append(nn.Sequential(nn.Conv2d(c+skip,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True),
                                      nn.Conv2d(o,o,3,padding=1,groups=o,bias=False),nn.Conv2d(o,o,1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True))); c=o
        s.head=nn.Conv2d(c,1,1)
    def forward(s,x):
        f=s.enc(x); y=f[-1]
        for u,k in zip(s.up,f[-2::-1]): y=u(torch.cat([F.interpolate(y,size=k.shape[-2:],mode='bilinear',align_corners=False),k],1))
        return s.head(y)
