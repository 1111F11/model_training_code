import torch.nn as nn
from torchvision.models.resnet import resnet18
from mmdet3d.registry import MODELS
import torch
from .bevencoder import Up

@MODELS.register_module()
class BevEncodeUpsample(nn.Module):
    def __init__(self, inC, outC, outC_shape, outC_split, instance_seg=True, embedded_dim=16, direction_pred=True, direction_dim=37, upsample_scale=4):
        super(BevEncodeUpsample, self).__init__()
        trunk = resnet18(pretrained=False, zero_init_residual=True)
        self.conv1 = nn.Conv2d(inC, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = trunk.bn1
        self.relu = trunk.relu

        self.layer1 = trunk.layer1
        self.layer2 = trunk.layer2
        self.layer3 = trunk.layer3

        self.up1 = Up(64 + 256, 256, scale_factor=4)
        self.up2 = Up(256 + 256, 256, scale_factor=2)
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=upsample_scale, mode='bilinear',
                        align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, outC, kernel_size=1, padding=0),
        )

        self.up1_shape = Up(64 + 256, 256, scale_factor=4)
        self.up2_shape = Up(256 + 256, 256, scale_factor=2)
        self.up3_shape = nn.Sequential(
            nn.Upsample(scale_factor=upsample_scale, mode='bilinear',
                        align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, outC_shape, kernel_size=1, padding=0),
        )

        self.up1_split = Up(64 + 256, 256, scale_factor=4)
        self.up2_split = Up(256 + 256, 256, scale_factor=2)
        self.up3_split = nn.Sequential(
            nn.Upsample(scale_factor=upsample_scale, mode='bilinear',
                        align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, outC_split, kernel_size=1, padding=0),
        )
        self.instance_seg = instance_seg
        if instance_seg:
            self.up1_embedded = Up(64 + 256, 256, scale_factor=4)
            self.up2_embedded = Up(256 + 256, 256, scale_factor=2)
            self.up3_embedded = nn.Sequential(
                nn.Upsample(scale_factor=upsample_scale, mode='bilinear',
                            align_corners=True),
                nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, embedded_dim, kernel_size=1, padding=0),
            )

        self.direction_pred = direction_pred
        if direction_pred:
            self.up1_direction = Up(64 + 256, 256, scale_factor=4)
            self.up2_direction = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear',
                            align_corners=True),
                nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, direction_dim, kernel_size=1, padding=0),
            )

    def forward(self, x):
        x_raw = x #(10,256,80,24)
        x = self.conv1(x)#(10,128,80,24)
        x = self.bn1(x)#(10,64,40,12)
        x_0 = self.relu(x) # 1/2 size (10,64,40,12)

        x1 = self.layer1(x_0) # 1/2 size (10,64,40,12)
        x = self.layer2(x1) # 1/4 size (10,128,20,6)
        x2 = self.layer3(x) # 1/8 size (10,128,10,3)

        #---------------------------
        x = self.up1(x2, x1) #1/2 size #(10,256,40,12)
        x = self.up2(x,x_raw) # 1 size #(10,256,80,24)
        x = self.up3(x) # 1 size #(10,16,640,192)

        #---------------------------
        x_shape = self.up1_shape(x2, x1) #1/2 size
        x_shape = self.up2_shape(x_shape,x_raw) # 1 size #(10,256,80,24)
        x_shape = self.up3_shape(x_shape) # 1 size #(10,16,640,192)

        #---------------------------
        x_split = self.up1_split(x2, x1) #1/2 size
        x_split = self.up2_split(x_split,x_raw) # 1 size #(10,256,80,24)
        x_split = self.up3_split(x_split) # 1 size #(10,16,640,192)

        if self.instance_seg:
            x_embedded = self.up1_embedded(x2, x1) # 1/2 size
            x_embedded = self.up2_embedded(x_embedded, x_raw) # 1 size
            x_embedded = self.up3_embedded(x_embedded) # 1 size #(10,16,640,192)
        else:
            x_embedded = None

        # if self.direction_pred:
        #     x_direction = self.up1_embedded(x2, x1)
        #     x_direction = self.up2_direction(x_direction)
        # else:
        # x_direction = None

        return x, x_shape,x_split,x_embedded # 1 size