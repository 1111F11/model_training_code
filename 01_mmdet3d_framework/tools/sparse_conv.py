from torch.autograd import Function
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

sparse_conv_single_gpu=['img_backbone.layer1.0.conv2', 'img_backbone.layer1.1.conv1', 'img_backbone.layer1.1.conv2', 'img_backbone.layer1.2.conv1', 'img_backbone.layer1.2.conv2', 'img_backbone.layer2.0.conv2', 'img_backbone.layer2.1.conv1', 'img_backbone.layer2.1.conv2', 'img_backbone.layer2.2.conv1', 'img_backbone.layer2.2.conv2', 'img_backbone.layer2.3.conv1', 'img_backbone.layer2.3.conv2', 'img_backbone.layer3.0.conv2', 'img_backbone.layer3.1.conv1', 'img_backbone.layer3.1.conv2', 'img_backbone.layer3.2.conv1', 'img_backbone.layer3.2.conv2', 'img_backbone.layer3.3.conv1', 'img_backbone.layer3.3.conv2', 'img_backbone.layer3.4.conv1', 'img_backbone.layer3.4.conv2', 'img_backbone.layer3.5.conv1', 'img_backbone.layer3.5.conv2', 'img_backbone.layer4.0.conv1', 'img_backbone.layer4.0.conv2', 'img_backbone.layer4.0.downsample.0', 'img_backbone.layer4.1.conv1', 'img_backbone.layer4.1.conv2', 'img_backbone.layer4.2.conv1', 'img_backbone.layer4.2.conv2', 'img_neck.lateral_convs.1.conv', 'img_neck.fpn_convs.1.conv', 'img_neck.fpn_convs.0.conv']
sparse_conv_muti_gpu=['module.img_backbone.layer1.0.conv2', 'module.img_backbone.layer1.1.conv1', 'module.img_backbone.layer1.1.conv2', 'module.img_backbone.layer1.2.conv1', 'module.img_backbone.layer1.2.conv2', 'module.img_backbone.layer2.0.conv2', 'module.img_backbone.layer2.1.conv1', 'module.img_backbone.layer2.1.conv2', 'module.img_backbone.layer2.2.conv1', 'module.img_backbone.layer2.2.conv2', 'module.img_backbone.layer2.3.conv1', 'module.img_backbone.layer2.3.conv2', 'module.img_backbone.layer3.0.conv2', 'module.img_backbone.layer3.1.conv1', 'module.img_backbone.layer3.1.conv2', 'module.img_backbone.layer3.2.conv1', 'module.img_backbone.layer3.2.conv2', 'module.img_backbone.layer3.3.conv1', 'module.img_backbone.layer3.3.conv2', 'module.img_backbone.layer3.4.conv1', 'module.img_backbone.layer3.4.conv2', 'module.img_backbone.layer3.5.conv1', 'module.img_backbone.layer3.5.conv2', 'module.img_backbone.layer4.0.conv1', 'module.img_backbone.layer4.0.conv2', 'module.img_backbone.layer4.0.downsample.0', 'module.img_backbone.layer4.1.conv1', 'module.img_backbone.layer4.1.conv2', 'module.img_backbone.layer4.2.conv1', 'module.img_backbone.layer4.2.conv2', 'module.img_neck.lateral_convs.1.conv', 'module.img_neck.fpn_convs.1.conv', 'module.img_neck.fpn_convs.0.conv']
class SRSTEfn(Function):    
    @staticmethod    
    def forward(ctx, weight, mask, decay):        
        ctx.save_for_backward(weight, mask)
        ctx.decay = decay
        return weight * mask    
    
    @staticmethod    
    def backward(ctx, grad_output):        
        weight, mask = ctx.saved_tensors
        return grad_output + ctx.decay * (1 - mask) * weight, None, None  
         
class SRSTEConv(nn.Conv2d):    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', M=4, N=2, decay=2e-2, **kwargs):        
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode, **kwargs)        
        self.M = M        
        self.N = N        
        self.enable = False
        self.decay = decay
        
    def extra_repr(self):
        return super().extra_repr() + f", enable={self.enable}, decay={self.decay}"    

    def reset_parameter(self):
        # self.weight.data 
        pass
        # model = create_model(args)
        # for name in sparse_layers:
        #     module = model.get_submodule(name)
        #     module.enable = True
        #     module.reset_parameter()
        #

    def sparsify(self):
        mask = self.sparsity_ohwi(self.weight, self.N, self.M)
        self.weight.data[:] = SRSTEfn.apply(self.weight, mask, self.decay)

    def sparsity_ohwi(self, w, N=2, M=4):        
        O, I, H, W = w.shape        
        w = w.detach().permute(0, 2, 3, 1).reshape(-1, M)        
        index  = torch.argsort(w.abs(), dim=1)[:, :M-N]        
        mask = torch.ones(w.shape, device=w.device, dtype=w.dtype)        
        mask = mask.scatter_(dim=1, index=index, value=0).reshape(O, H, W, I)        
        return mask.permute(0, 3, 1, 2).contiguous()    
    
    def forward(self, x):
        if self.enable:
            mask = self.sparsity_ohwi(self.weight, self.N, self.M)        
            w    = SRSTEfn.apply(self.weight, mask, self.decay)        
            return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        
