from torch import nn
import torchvision
import torch
from .attention import RNNEncoder
from .regressor import Regressor

__all__ = ['ResNet', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
           'resnet152']

depth2models = {18: torchvision.models.resnet18, 
                50: torchvision.models.resnet50}

class ResNet(nn.Module):
    def __init__(self, depth=18):
        super(ResNet, self).__init__()
        resnet=depth2models[depth](weights=None)

        resnet=nn.Sequential(*list(resnet.children())[:-1])
        self.resnet = resnet

    def forward(self, x):
        output = self.resnet(x)
        return output


class Resnet_Rnn_Backbone(nn.Module):
    def __init__(self, extract_num=512, hidden_num=64, depth=18):
        super(Resnet_Rnn_Backbone, self).__init__()
        self.resnet=ResNet(depth=depth)
        self.time_extractor = RNNEncoder(extract_num, hidden_num, rnn_type="LSTM")
        self.regressor = Regressor(2*hidden_num,hidden_num)
    
    def forward(self, input):
        input_list = input["face"]
        conv_output_list = []
        rnn_output_list = []
        # 序列长度不一致，需要逐个提取出来处理
        for seq in input_list:
            conv_output = self.resnet(seq)
            conv_output = conv_output.squeeze(-1).squeeze(-1)
            conv_output_list.append(conv_output)
        for seq in conv_output_list:
            rnn_output = self.time_extractor(seq)
            rnn_output_list.append(rnn_output)
        # rnn输出后长度一致，进行合并处理
        features = torch.stack(rnn_output_list)
        output = self.regressor(features)
        return output
    
    def get_feature(self, input):
        input_list = input["face"]
        conv_output_list = []
        rnn_output_list = []
        # 序列长度不一致，需要逐个提取出来处理
        for seq in input_list:
            conv_output = self.resnet(seq)
            conv_output = conv_output.squeeze(-1).squeeze(-1)
            conv_output_list.append(conv_output)
        for seq in conv_output_list:
            rnn_output = self.time_extractor(seq)
            rnn_output_list.append(rnn_output)
        # rnn输出后长度一致，进行合并处理
        features = torch.stack(rnn_output_list)
        return features
    
    def get_cnn_feature(self, input):
        input_list = input["face"]
        conv_output_list = []
        # 序列长度不一致，需要逐个提取出来处理
        for seq in input_list:
            conv_output = self.resnet(seq)
            conv_output = conv_output.squeeze(-1).squeeze(-1)
            conv_output_list.append(conv_output)
        return conv_output_list
    
    def get_rnn_feature(self, input):
        input_list = input["face"]
        conv_output_list = []
        rnn_output_list = []
        # 序列长度不一致，需要逐个提取出来处理
        for seq in input_list:
            conv_output = self.resnet(seq)
            conv_output = conv_output.squeeze(-1).squeeze(-1)
            conv_output_list.append(conv_output)
        for seq in conv_output_list:
            rnn_output = self.time_extractor.get_all_hidden(seq)
            rnn_output_list.append(rnn_output)
        return rnn_output_list
    

    