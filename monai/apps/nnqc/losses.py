# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Losses used by nnQC's autoencoder training."""


import torch
import torch.nn as nn
import torch


def KL_loss(z_mu, z_sigma):
    kl_loss = 0.5 * torch.sum(
        z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1,
        dim=list(range(1, len(z_sigma.shape))),
    )
    return torch.sum(kl_loss) / kl_loss.shape[0]


class MultiComponentLoss():
    def __init__(self, functions, settling_epochs_BKGDLoss, settling_epochs_BKMSELoss):
        self.MSELoss = self.MSELoss()
        self.BKMSELoss = self.BKMSELoss()
        self.BKGDLoss = self.BKGDLoss()
        self.GDLoss = self.GDLoss()
        self.functions = functions
        self.settling_epochs_BKGDLoss = settling_epochs_BKGDLoss
        self.settling_epochs_BKMSELoss = settling_epochs_BKMSELoss

    class BKMSELoss:
        def __init__(self):
            self.MSELoss = nn.MSELoss()
        def __call__(self, prediction, target):
            return self.MSELoss(prediction, target)

    class MSELoss:
        def __init__(self):
            self.MSELoss = nn.MSELoss()
        def __call__(self, prediction, target):
            return self.MSELoss(prediction[:,1:], target[:,1:])

    class BKGDLoss:
        def __call__(self, prediction, target):
            intersection = torch.sum(prediction * target, dim=(1,2,3))
            cardinality = torch.sum(prediction + target, dim=(1,2,3))
            dice_score = 2. * intersection / (cardinality + 1e-6)
            return torch.mean(1 - dice_score)
    
    class GDLoss:
        def __call__(self, x, y):
            tp = torch.sum(x * y, dim=(0,2,3))
            fp = torch.sum(x * (1-y), dim=(0,2,3))
            fn = torch.sum((1-x) * y, dim=(0,2,3))
            nominator = 2*tp + 1e-06
            denominator = 2*tp + fp + fn + 1e-06
            dice_score =- (nominator / (denominator+1e-6))[1:].mean()
            return dice_score

    def __call__(self, prediction, target, epoch, validation=False):
        contributes = {f: self.__dict__[f](prediction, target) for f in self.functions}
        if "BKGDLoss" in contributes and epoch < self.settling_epochs_BKGDLoss:
            contributes["BKGDLoss"] += self.BKGDLoss(prediction[:,1:], target[:,1:])
        if "BKMSELoss" in contributes and epoch < self.settling_epochs_BKMSELoss:
            contributes["BKMSELoss"] += self.BKMSELoss(prediction[:,1:], target[:,1:])
        contributes["Total"] = sum(contributes.values())
        if validation:
            return {k: v.item() for k,v in contributes.items()}
        else:
            return contributes["Total"]
