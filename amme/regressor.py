import torch.nn as nn
import torch.nn.functional as F

class Regressor(nn.Module):# 最终的分类器，用于输出预测分数

    def __init__(self,inputNum,hiddenNum):#初始化函数
        super(Regressor, self).__init__()#继承父类初始化函数
        self.fc1 = nn.Linear(inputNum, hiddenNum)
        #self.fc2 = nn.Linear(hiddenNum, hiddenNum, bias = True)
        self.fc3 = nn.Linear(hiddenNum, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = F.selu(x)
        # x = self.fc2(x)
        # fea = F.selu(x)
        x = self.fc3(x)
        out = F.sigmoid(x)
        return out
