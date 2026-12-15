import torch
from torch.nn import LSTMCell
import torch.jit as jit
from typing import List, Tuple, Optional
from torch import Tensor

class LSTM(jit.ScriptModule):

    def __init__(self, input_dynamic_channels, input_static_channels, code_dim, output_channels, dropout=0.5, batch_first=True):
        super(LSTM, self).__init__()
        # PARAMETERS
        self.input_dynamic_channels = input_dynamic_channels
        self.input_static_channels = input_static_channels
        self.code_dim = code_dim
        self.output_channels = output_channels
        self.batch_first = batch_first
        # LAYERS
        self.cell = LSTMCell(input_size=input_dynamic_channels+input_static_channels, hidden_size=code_dim, bias=True)
        self.dropout = torch.nn.Dropout(p=dropout)
        self.out = torch.nn.Linear(in_features=self.code_dim, out_features=self.output_channels)

    def init_state(self, bsz):
        weight = next(self.parameters())
        return (weight.new_zeros(bsz, self.code_dim), weight.new_zeros(bsz, self.code_dim))

    def forward(self, x_dynamic, x_static: Optional[Tensor] = None, state: Tuple[Tensor, Tensor] = None):
        # Concatenate dynamic and static inputs if static input is provided
        if x_static is not None:
            x = torch.cat((x_dynamic, x_static), dim=-1)
        else:
            assert(self.input_static_channels == 0)
            x = x_dynamic

        if self.batch_first == False:
            inputs = x.unbind(0)
        else:
            inputs = x.unbind(1)
        
        hidden_states = torch.jit.annotate(List[Tensor], [])
        cell_states = torch.jit.annotate(List[Tensor], [])
        for i in range(len(inputs)):
            state = self.cell(inputs[i], state)
            hidden_states += [state[0]]
            cell_states += [state[1]]
        hidden_states = torch.stack(hidden_states)
        hidden_states = hidden_states.transpose(0,1)
        cell_states = torch.stack(cell_states)
        cell_states = cell_states.transpose(0,1)
        outputs = self.dropout(hidden_states)
        outputs = self.out(outputs)
        return outputs, hidden_states, cell_states