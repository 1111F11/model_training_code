import torch
import torch.nn as nn
from mmcv.cnn import Conv2d, Linear



class CGRUCellLinear(nn.Module):
    def __init__(self, num_query, input_channels):
        super(CGRUCellLinear, self).__init__()
        self.num_query = num_query
        self.input_channels = input_channels
        self.linear1 = nn.Sequential(Linear(self.input_channels*2, 2 * self.input_channels))
        self.linear2 = nn.Sequential(Linear(self.input_channels*2, self.input_channels))
    
    def forward(self, inputs=None, hidden_state=None):
        if hidden_state is None:
            htprev = torch.zeros(inputs.shape).cuda()
        else:
            htprev = hidden_state
        combined_1 = torch.cat((inputs, htprev), -1)  # X_t + H_t-1
        gates = self.linear1(combined_1) # W * (X_t + H_t-1)

        zgate, rgate = torch.split(gates, self.input_channels, dim=-1)
        z = torch.sigmoid(zgate)
        r = torch.sigmoid(rgate)
            
        combined_2 = torch.cat((inputs, r * htprev),-1)  # h' = tanh(W*(x+r*H_t-1))
        ht = self.linear2(combined_2)
        ht = torch.tanh(ht)
        htnext = (1 - z) * htprev + z * ht
        return htnext