import torch
import torch.nn as nn
import torch.jit as jit
from models.LSTM import LSTM
    
class LSTM_HMTL_CMB(jit.ScriptModule):
    def __init__(self, input_dynamic_1_channels, input_dynamic_2_channels, input_dynamic_3_channels, input_static_channels, code_dim, n1_out, n2_out, n3_out, dropout=0.5, batch_first=True):
        super(LSTM_HMTL_CMB, self).__init__()
        # Parameters
        self.input_dynamic_1_channels = input_dynamic_1_channels
        self.input_dynamic_2_channels = input_dynamic_2_channels
        self.input_dynamic_3_channels = input_dynamic_3_channels
        self.input_static_channels = input_static_channels
        self.code_dim = code_dim
        self.n1_out = n1_out
        self.n2_out = n2_out
        self.n3_out = n3_out
        self.batch_first = batch_first
        
        # Layers
        self.layer1 = LSTM(input_dynamic_1_channels, input_static_channels, code_dim, n1_out, dropout, batch_first)
        self.layer2 = LSTM(input_dynamic_2_channels, input_static_channels, code_dim, n2_out, dropout, batch_first)
        self.layer3 = LSTM(input_dynamic_3_channels + n1_out + n2_out, input_static_channels, code_dim, n3_out, dropout, batch_first)
        
    def init_state(self, bsz):
        weight = next(self.parameters())
        return (weight.new_zeros(bsz, self.code_dim), weight.new_zeros(bsz, self.code_dim))

    def forward(self, x_dynamic_1, x_dynamic_2, x_dynamic_3, x_static, state1, state2, state3):
        outputs1, hidden_states1, cell_states1 = self.layer1(x_dynamic_1, x_static, state1)
        outputs2, hidden_states2, cell_states2 = self.layer2(x_dynamic_2, x_static, state2)
        combined_inp = torch.cat((x_dynamic_3, outputs1, outputs2), dim=-1)
        outputs3, hidden_states3, cell_states3 = self.layer3(combined_inp, x_static, state3)

        return outputs1, hidden_states1, cell_states1, outputs2, hidden_states2, cell_states2, outputs3, hidden_states3, cell_states3