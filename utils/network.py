# -*- coding: utf-8 -*-
# @Time    : 2023/07/07
# @Author  : Siyang Li
# @File    : network.py
import numpy as np
import torch as tr
import torch.nn as nn

from models.EEGNet import EEGNet_feature, EEGNet
from models.FC import FC, FC_xy
from models.ShallowConvNet import ShallowConvNet
from models.DBConformer import DBConformer
from models.DGMambaConformer import DGMambaConformer
from models.FastGatedConformer import FastGatedConformer
from models.DBConformerAblations import FGTMSpatialFGTM, FGTMSpatialTransformer, TemporalTransformerNoSpatialTransformer


def infer_feature_deep_dim_no_side_effect(netF, args, input_shape):
    was_training = netF.training
    cpu_rng_state = tr.get_rng_state()
    cuda_rng_states = tr.cuda.get_rng_state_all() if tr.cuda.is_available() else None
    try:
        netF.eval()
        with tr.no_grad():
            dummy = tr.zeros(*input_shape)
            features = netF(dummy)
            if isinstance(features, tuple):
                features = features[0]
            args.feature_deep_dim = int(features.reshape(features.size(0), -1).shape[1])
    finally:
        netF.train(was_training)
        tr.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            tr.cuda.set_rng_state_all(cuda_rng_states)



def backbone_net(args, return_type='y'):
    try:
        F1, D, F2 = args.F1, args.D, args.F2
    except:
        F1, D, F2 = 4, 2, 8
    print('F1, D, F2:', F1, D, F2)
    netF = EEGNet_feature(n_classes=args.class_num,
                          Chans=args.chn,
                          Samples=args.time_sample_num,
                          kernLenght=int(args.sample_rate // 2),
                          F1=F1,
                          D=D,
                          F2=F2,
                          dropoutRate=args.dropoutRate,  # TODO: 0.25 in within, 0.5 in cross-subject
                          norm_rate=0.5)
    infer_feature_deep_dim_no_side_effect(netF, args, (2, 1, args.chn, args.time_sample_num))
    if return_type == 'y':
        netC = FC(args.feature_deep_dim, args.class_num)
    elif return_type == 'xy':
        netC = FC_xy(args.feature_deep_dim, args.class_num)
    return netF, netC

def backbone_net_dbconformer(args):
    netF = DBConformer(args, emb_size=args.emb_size, tem_depth=args.transformer_depth_tem, chn_depth=args.transformer_depth_chn, chn=args.chn, n_classes=args.class_num)  # TODO
    return netF

def backbone_net_dgmambaconformer(args):
    netF = DGMambaConformer(args, emb_size=args.emb_size, tem_depth=args.transformer_depth_tem, chn_depth=args.transformer_depth_chn, chn=args.chn, n_classes=args.class_num)
    return netF

def backbone_net_fastgatedconformer(args):
    netF = FastGatedConformer(args, emb_size=args.emb_size, tem_depth=args.transformer_depth_tem, chn_depth=args.transformer_depth_chn, chn=args.chn, n_classes=args.class_num)
    return netF

def backbone_net_fgtm_spatial_transformer(args):
    netF = FGTMSpatialTransformer(args, emb_size=args.emb_size, tem_depth=args.transformer_depth_tem, chn_depth=args.transformer_depth_chn, chn=args.chn, n_classes=args.class_num)
    return netF

def backbone_net_fgtm_spatial_fgtm(args):
    netF = FGTMSpatialFGTM(args, emb_size=args.emb_size, tem_depth=args.transformer_depth_tem, chn_depth=args.transformer_depth_chn, chn=args.chn, n_classes=args.class_num)
    return netF

def backbone_net_temporal_transformer_no_spatial_transformer(args):
    netF = TemporalTransformerNoSpatialTransformer(args, emb_size=args.emb_size, tem_depth=args.transformer_depth_tem, chn_depth=args.transformer_depth_chn, chn=args.chn, n_classes=args.class_num)
    return netF

def backbone_net_shallow(args, return_type='y'):
    try:
        F1, D, F2 = args.F1, args.D, args.F2
    except:
        F1, D, F2 = 4, 2, 8
    print('F1, D, F2:', F1, D, F2)
    netF = ShallowConvNet(n_classes=args.class_num,
                          input_ch=args.chn,
                          input_time=args.time_sample_num,
                          batch_norm=True,
                          batch_norm_alpha=0.1)
    infer_feature_deep_dim_no_side_effect(netF, args, (2, 1, args.chn, args.time_sample_num))
    if return_type == 'y':
        netC = FC(args.feature_deep_dim, args.class_num)
    elif return_type == 'xy':
        netC = FC_xy(args.feature_deep_dim, args.class_num)
    return netF, netC



def netClf(args, return_type):
    if return_type == 'y':
        netC = FC(args.projector_dim2, args.class_num)
    elif return_type == 'xy':
        netC = FC_xy(args.projector_dim2, args.class_num)
    return netC



def netFea(args):
    try:
        F1, D, F2 = args.F1, args.D, args.F2
    except:
        F1, D, F2 = 4, 2, 8
    print('F1, D, F2:', F1, D, F2)
    netF = EEGNet_feature(n_classes=args.class_num,
                          Chans=args.chn,
                          Samples=args.time_sample_num,
                          kernLenght=int(args.sample_rate // 2),
                          F1=F1,
                          D=D,
                          F2=F2,
                          dropoutRate=0.25,
                          norm_rate=0.5)
    return netF


# def encoder(args, nhead, nlayer):
#     encoder_layers = TransformerEncoderLayer(args.dim_e, dim_feedforward=2 * args.dim_e,
#                                              nhead=nhead, )  # 2 heads in EEGNet, 5 in shallow
#     transformer_encoder = TransformerEncoder(encoder_layers, nlayer).cuda()  # 2 layers in EEGNet, 4 in shallow
#     return transformer_encoder
#
#
# def projector(args):
#     projector_t = nn.Sequential(
#         nn.Linear(args.dim_p, args.projector_dim1),  # TODO multiply configs.input_channels
#         nn.BatchNorm1d(args.projector_dim1),
#         nn.ReLU(),  # delete nonlinear --> worse performance
#         nn.Linear(args.projector_dim1, args.projector_dim2),
#         nn.BatchNorm1d(args.projector_dim2),
#         nn.ReLU(),  # delete nonlinear --> worse performance
#     ).cuda()
#     return projector_t

def encoder(args, nhead, nlayer):
    """Transformer Encoder处理脑电信号"""
    encoder_layer = TransformerEncoderLayer(
        d_model=args.dim_e,  # 维度
        nhead=nhead,  # 多头注意力
        dim_feedforward=max(2 * args.dim_e, 128),  # 动态设置dim_feedforward
        dropout=0.1,  # 避免过拟合
        batch_first=True  # 使得 (N, T, C) 格式兼容
    )
    transformer_encoder = TransformerEncoder(encoder_layer, num_layers=nlayer)
    return transformer_encoder

def projector(args):
    """用于降维和特征提取"""
    projector_t = nn.Sequential(
        nn.Linear(args.dim_p, args.projector_dim1),
        nn.LayerNorm(args.projector_dim1),  # within场景替换 BatchNorm1d 更适合小批量 EEG 训练
        nn.ReLU(inplace=True),
        nn.Linear(args.projector_dim1, args.projector_dim2),
        nn.Tanh()  # 归一化输出
    )
    return projector_t


def encoder_t(args):
    encoder_layers = TransformerEncoderLayer(args.dim_e, dim_feedforward=2 * args.dim_e,
                                             nhead=2, )  # 2 heads in EEGNet, 5 in shallow
    transformer_encoder = TransformerEncoder(encoder_layers, 2).cuda()  # 2 layers in EEGNet, 4 in shallow
    return transformer_encoder


def projector_t(args):
    projector_t = nn.Sequential(
        nn.Linear(args.dim_p, args.projector_dim1),  # TODO multiply configs.input_channels
        nn.BatchNorm1d(args.projector_dim1),
        nn.ReLU(),
        nn.Linear(args.projector_dim1, args.projector_dim2)).cuda()
    return projector_t


def encoder_f(args):
    encoder_layers = TransformerEncoderLayer(args.dim_e, dim_feedforward=2 * args.dim_e,
                                             nhead=2, )  # 2 heads in EEGNet, 5 in shallow
    transformer_encoder = TransformerEncoder(encoder_layers, 2).cuda()  # 2 layers in EEGNet, 4 in shallow
    return transformer_encoder


def projector_f(args):
    projector_t = nn.Sequential(
        nn.Linear(args.dim_p, args.projector_dim1),  # TODO multiply configs.input_channels
        nn.BatchNorm1d(args.projector_dim1),
        nn.ReLU(),
        nn.Linear(args.projector_dim1, args.projector_dim2)).cuda()
    return projector_t


def encoder_s(args):
    encoder_layers = TransformerEncoderLayer(args.dim_e, dim_feedforward=2 * args.dim_e,
                                             nhead=2, )  # 2 heads in EEGNet, 5 in shallow
    transformer_encoder = TransformerEncoder(encoder_layers, 2).cuda()  # 2 layers in EEGNet, 4 in shallow
    return transformer_encoder


def projector_s(args):
    projector_t = nn.Sequential(
        nn.Linear(args.dim_p, args.projector_dim1),  # TODO multiply configs.input_channels
        nn.BatchNorm1d(args.projector_dim1),
        nn.ReLU(),
        nn.Linear(args.projector_dim1, args.projector_dim2)).cuda()
    return projector_t


def projector_onelayer(args):
    projector_t = nn.Linear(args.feature_deep_dim, args.projector_dim2).cuda()
    return projector_t


# dynamic change the weight of the domain-discriminator
def calc_coeff(iter_num, alpha=10.0, max_iter=10000.0):
    return float(2.0 / (1.0 + np.exp(-alpha * iter_num / max_iter)) - 1)


def init_weights(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
    elif classname.find('Linear') != -1:
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)


class Net_ln2(nn.Module):
    def __init__(self, n_feature, n_hidden, bottleneck_dim):
        super(Net_ln2, self).__init__()
        self.act = nn.ReLU()
        self.fc1 = nn.Linear(n_feature, n_hidden)
        self.ln1 = nn.LayerNorm(n_hidden)
        self.fc2 = nn.Linear(n_hidden, bottleneck_dim)
        self.fc2.apply(init_weights)
        self.ln2 = nn.LayerNorm(bottleneck_dim)

    def forward(self, x):
        x = self.act(self.ln1(self.fc1(x)))
        x = self.act(self.ln2(self.fc2(x)))
        x = x.view(x.size(0), -1)
        return x


class Net_CFE(nn.Module):
    def __init__(self, input_dim=310, bottleneck_dim=64):
        if input_dim < 256:
            print('\nwarning', 'input_dim < 256')
        super(Net_CFE, self).__init__()
        self.module = nn.Sequential(
            nn.Linear(input_dim, 256),
            # nn.BatchNorm1d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Linear(256, 128),
            # nn.BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Linear(128, bottleneck_dim),  # default 64
            # nn.BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x):
        x = self.module(x)
        return x


class feat_bottleneck(nn.Module):
    def __init__(self, feature_dim, bottleneck_dim=256, type="ori"):
        super(feat_bottleneck, self).__init__()
        self.bn = nn.BatchNorm1d(bottleneck_dim, affine=True)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.5)
        self.bottleneck = nn.Linear(feature_dim, bottleneck_dim)
        self.bottleneck.apply(init_weights)
        self.type = type

    def forward(self, x):
        x = self.bottleneck(x)
        if self.type == "bn":
            x = self.bn(x)
        return x


class feat_classifier(nn.Module):
    def __init__(self, class_num, hidden_dim, type="linear"):
        super(feat_classifier, self).__init__()
        self.type = type
        if type == 'wn':
            self.fc = weightNorm(nn.Linear(hidden_dim, class_num), name="weight")
            self.fc.apply(init_weights)
        else:
            self.fc = nn.Linear(hidden_dim, class_num)
            self.fc.apply(init_weights)

    def forward(self, x):
        x = self.fc(x)
        return x


class feat_classifier_xy(nn.Module):
    def __init__(self, class_num, bottleneck_dim, type="linear"):
        super(feat_classifier_xy, self).__init__()
        self.type = type
        if type == 'wn':
            self.fc = weightNorm(nn.Linear(bottleneck_dim, class_num), name="weight")
            self.fc.apply(init_weights)
        else:
            self.fc = nn.Linear(bottleneck_dim, class_num)
            self.fc.apply(init_weights)

    def forward(self, x):
        y = self.fc(x)
        return x, y


class scalar(nn.Module):
    def __init__(self, init_weights):
        super(scalar, self).__init__()
        self.w = nn.Parameter(tr.tensor(1.) * init_weights)

    def forward(self, x):
        x = self.w * tr.ones((x.shape[0]), 1).cuda()
        x = tr.sigmoid(x)
        return x


def grl_hook(coeff):
    def fun1(grad):
        return -coeff * grad.clone()

    return fun1


class Discriminator(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=2048):
        super(Discriminator, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.ln1 = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.ln2 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.ln1(x))
        x = self.ln2(self.bn(x))
        y = tr.sigmoid(x)
        return y


class AdversarialNetwork(nn.Module):
    def __init__(self, in_feature, hidden_size1, hidden_size2):
        super(AdversarialNetwork, self).__init__()
        self.ad_layer1 = nn.Linear(in_feature, hidden_size1)
        self.ad_layer2 = nn.Linear(hidden_size1, hidden_size2)
        self.ad_layer3 = nn.Linear(hidden_size2, 1)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.5)
        self.sigmoid = nn.Sigmoid()
        self.apply(init_weights)
        self.iter_num = 0
        self.alpha = 10
        self.max_iter = 10000.0

    def forward(self, x):
        if self.training:
            self.iter_num += 1
        coeff = calc_coeff(self.iter_num, self.alpha, self.max_iter)
        x = x * 1.0
        x.register_hook(grl_hook(coeff))
        x = self.ad_layer1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.ad_layer2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        y = self.ad_layer3(x)
        y = self.sigmoid(y)
        return y

    def output_num(self):
        return 1

    def get_parameters(self):
        return [{"params": self.parameters(), "lr_mult": 10, 'decay_mult': 2}]

