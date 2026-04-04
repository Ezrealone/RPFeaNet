import torch
import torch.nn as nn
import torch.nn.functional as F
#package for LGFFM
from sam2.build_sam import build_sam2
from LGFFM.common import FDMM, Local_block, MMF
from LGFFM.Model import Adapter, BasicConv2d, RFB_modified, ConvBNReLU, LayerNorm
#package for CVNet
from einops import rearrange, repeat
import open_clip
from torch.nn import Conv2d, Dropout
from functools import reduce
from operator import mul
from torch.nn.modules.utils import _pair
from CVNet.utils.path_hyperparameter import ph
from timm.models.vision_transformer import VisionTransformer
#package for delight_sam
from Extracted_sam.common import LayerNorm2d
from Extracted_sam.student_encoder import SemiTViT
#package for fusion
from DASF_Model.Model import upms,R1,R2,Permute,mamba_init,MAMBA
import math
from mamba_ssm.ops.selective_scan_interface import SelectiveScanFn, selective_scan_fn
from mamba_ssm import Mamba
from causal_conv1d import causal_conv1d_fn
#package for decoder
from FreqMoE.models.FreqMoE import Block,FreqDecompMoE


#LGFFM
class LGFFM(nn.Module):
    def __init__(self, checkpoint_path=None,decode_channels=96,dropout=0.1,window_size=8,num_classes=1,
                 conv_depths=(2, 2, 2, 2), conv_dims=(144, 288, 576, 1152), conv_drop_path_rate=0.) -> None:
        super(LGFFM, self).__init__()
        model_cfg = "sam2_hiera_l.yaml"
        if checkpoint_path:
            model = build_sam2(model_cfg, checkpoint_path)
        else:
            model = build_sam2(model_cfg)
        del model.sam_mask_decoder
        del model.sam_prompt_encoder
        del model.memory_encoder
        del model.memory_attention
        del model.mask_downsample
        del model.obj_ptr_tpos_proj
        del model.obj_ptr_proj
        del model.image_encoder.neck
        self.encoder = model.image_encoder.trunk

        for param in self.encoder.parameters():
            param.requires_grad = False

        blocks = []
        for block in self.encoder.blocks:
            blocks.append(
                Adapter(block)
            )
        self.encoder.blocks = nn.Sequential(
            *blocks
        )

        self.rfb1 = RFB_modified(144, 96)
        self.rfb2 = RFB_modified(288, 96)
        self.rfb3 = RFB_modified(576, 96)
        self.rfb4 = RFB_modified(1152, 96)
        self.rfb5 = RFB_modified(144, 96)

        self.segmentation_head = nn.Sequential(ConvBNReLU(decode_channels, decode_channels),
                                               nn.Dropout2d(p=dropout, inplace=True),
                                               nn.Conv2d(decode_channels, num_classes, kernel_size=1))
        self.down = nn.Conv2d(in_channels=2*decode_channels,out_channels=decode_channels,kernel_size=1)

        ###### Frequency Domain Mapping Module #######
        self.fuseFeature = FDMM(in_ch=3 * decode_channels, out_ch=decode_channels)


        ###### Local Feature Block #######

        self.downsample_layers = nn.ModuleList()  # stem + 3 stage downsample
        stem = nn.Sequential(nn.Conv2d(3, conv_dims[0], kernel_size=4, stride=4),
                             LayerNorm(conv_dims[0], eps=1e-6, data_format="channels_first"))
        self.downsample_layers.append(stem)

        # stage2-4 downsample
        for i in range(3):
            downsample_layer = nn.Sequential(LayerNorm(conv_dims[i], eps=1e-6, data_format="channels_first"),
                                             nn.Conv2d(conv_dims[i], conv_dims[i + 1], kernel_size=2, stride=2))
            self.downsample_layers.append(downsample_layer)
        self.stages = nn.ModuleList()  # 4 feature resolution stages, each consisting of multiple blocks
        dp_rates = [x.item() for x in torch.linspace(0, conv_drop_path_rate, sum(conv_depths))]
        cur = 0

        # Build stacks of blocks in each stage
        for i in range(4):
            stage = nn.Sequential(
                *[Local_block(dim=conv_dims[i], drop_rate=dp_rates[cur + j])
                  for j in range(conv_depths[i])]
            )
            self.stages.append((stage))
            cur += conv_depths[i]

        self.align1 = MMF()
        self.align2 = MMF()


    def forward(self, x):
        h, w = x.size()[-2:]
        x1, x2, x3, x4 = self.encoder(x)
        # res1,res2,res3,res4 = self.rfb1(x1), self.rfb2(x2), self.rfb3(x3), self.rfb4(x4)
        
        ######  Local Branch ######
        x_l = self.downsample_layers[0](x)
        x_l_1 = self.stages[0](x_l) + x1
        x_l = self.downsample_layers[1](x_l_1)
        x_l_2 = self.stages[1](x_l) + x2
        x_l = self.downsample_layers[2](x_l_2)
        x_l_3 = self.stages[2](x_l) + x3
        x_l = self.downsample_layers[3](x_l_3)
        x_l_4 = self.stages[3](x_l) + x4

        change_channel = self.rfb5(x1)

        res1, res2, res3, res4 = self.rfb1(x_l_1), self.rfb2(x_l_2), self.rfb3(x_l_3), self.rfb4(x_l_4)
        return res1,res2,res3,res4,change_channel

#CVNet
class PromotVisionTransformer(VisionTransformer):
    def __init__(self, *args, **kwargs):
        # 调用父类的初始化方法
        super().__init__(img_size=ph.img_size_vit,
                         num_classes=ph.num_classes_vit,
                         global_pool=ph.global_pool_vit,
                         class_token=ph.class_token_vit)
        
        # 添加子类的自定义层
        # print(ph.drop_out)
        self.prompt_dropout_me = Dropout(ph.drop_out)
        # print(self.prompt_dropout_me)
        self.num_tokens=ph.num_promot_tokens
        self.promot_patch_size = _pair(16)
        self.prompt_dim=768
        self.promot_deep=ph.promot_deep
        self.prompt_proj=nn.Identity()

        #第一层的
        val = math.sqrt(6. / float(3 * reduce(mul, self.promot_patch_size, 1) + self.prompt_dim))  # noqa
        self.prompt_embeddings = nn.Parameter(torch.zeros(
            1, self.num_tokens, self.prompt_dim))
        # xavier_uniform initialization
        nn.init.uniform_(self.prompt_embeddings.data, -val, val)

        #后面层的
        if self.promot_deep:
            total_d_layer = ph.transformer_layers-1
            self.deep_prompt_embeddings = nn.Parameter(torch.zeros(
            total_d_layer, self.num_tokens, self.prompt_dim))
            # xavier_uniform initialization
            nn.init.uniform_(self.deep_prompt_embeddings.data, -val, val)
    def load_parent_params(self, parent_model):
        # 直接加载父类模型的参数
        self.load_state_dict(parent_model.state_dict(),strict=False)
        self.frozen_paramters()
    def print_gradients_info(self):
        """直接打印每个参数的名称及其是否有梯度"""
        for name, param in self.named_parameters():
            # has_grad = param.grad is not None
            print(f"{name}: requires_grad={param.requires_grad}")
        
    def frozen_paramters(self):
        """冻结clip全部的参数"""
        # print("我的参数冻结了")
        for name, param in self.named_parameters():
            if "prompt_embeddings" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
    def incorporate_prompt(self,x):
        b,c,h,w=x.shape
        x=self.patch_embed(x)  #打patch 加上 位置编码
        x=self._pos_embed(x)
        x=self.patch_drop(x) #这里其实没drop
        x=self.norm_pre(x) #这里其实也没有norm 
        # print(x.shape)
        # print(self.prompt_embeddings.shape)
        x = torch.cat((
            self.prompt_dropout_me(self.prompt_proj(self.prompt_embeddings).expand(b, -1, -1)),
            x[:, 0:, :]
        ), dim=1)
    # (batch_size, cls_token + n_prompt + n_patches, hidden_dim)
        return x
    def forward_deep_prompt(self,x):
        b,l,c=x.shape
        for i, blk in enumerate(self.blocks):
            # x = blk(x)
            if i == 0:
                # hidden_states = self.encoder.layer[i](x)
                x=blk(x)
            else:
                if i <= self.deep_prompt_embeddings.shape[0]:
                    deep_prompt_emb = self.prompt_dropout_me(self.prompt_proj(
                        self.deep_prompt_embeddings[i-1]).expand(b, -1, -1))

                    x = torch.cat((
                        deep_prompt_emb,
                        x[:, (self.num_tokens):, :]
                    ), dim=1)

                x=blk(x)
        return x
    def forward_me(self,x):
        # print("forward_me 到这里了")
        # pass
        x=self.incorporate_prompt(x) #第一层插入
        x=self.forward_deep_prompt(x)
        # print(x.shape)
        x_last_256 = x[:, -256:, -256:]
        # self.print_gradients_info()
        return x_last_256


    def forward(self, x):
        # 使用父类的 forward_features 方法
        x=self.forward_me(x)
        return x.unsqueeze(dim=1)

#Delight_sam
class CDDeLightBackbone(nn.Module):
    """
    Change Detection 版本的 De-Light 分支：
      - 干净的 DC-Encoder（SemiTViT 去掉 Modality Controller）
      - SP-Generator（patch_decoder + dense_prompter）
    支持两时相输入：差分 or 拼接。

    forward 返回:
      - feat:        [B, 256, 64, 64] 主干特征 h
      - patch_logit: [B, 1, 32, 32]   patch 级 logits (p_hat)
      - patch_feat:  [B, 256, 64, 64] dense prompt 特征
      - loss_sppg:   标量，若提供 gt_mask 则为 patch-level BCE，否则为 None
    """

    def __init__(
        self,
        img_size: int = 256,
        in_chans: int = 3,
        use_diff: bool = True,   # True: 输入差分; False: 输入拼接
        patch_pool_ks: int = 32,
        sam_pretrain: str | None = None,
    ):
        super().__init__()
        self.use_diff = use_diff
        self.patch_pool_ks = patch_pool_ks

        # 如果用拼接，两时相 -> 6 通道
        encoder_in_chans = in_chans if use_diff else in_chans * 2

        # === DC-Encoder：SemiTViT（已经手工去掉了 Modality Controller） ===
        self.encoder = SemiTViT(
            img_size=img_size,
            in_chans=encoder_in_chans,
            num_classes=0,
            embed_dims=[64, 128, 160, 320],
            depths=[2, 2, 6, 2],
            num_heads=[2, 4, 5, 10],
            window_sizes=[7, 7, 14, 7],
            mlp_ratio=4.,
            drop_rate=0.,
            drop_path_rate=0.0,
            use_checkpoint=False,
            mbconv_expand_ratio=4.0,
            local_conv_size=3,
            layer_lr_decay=0.8,
        )

        # === SP-Generator: Patch Generator ===
        self.patch_decoder = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=2, stride=2),   # 64x64 -> 32x32
            LayerNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        # === SP-Generator: Prompt Encoder ===
        self.dense_prompter = nn.Sequential(
            nn.Conv2d(1, 256, kernel_size=1),
            LayerNorm2d(256),
            nn.GELU(),
        )

        # === 可选：加载 SAM 的预训练权重 ===
        if sam_pretrain is not None:
            self.load_sam_pretrain(sam_pretrain, in_chans=encoder_in_chans)

    @torch.no_grad()
    def load_sam_pretrain(self, ckpt_path: str, in_chans: int = 3):
        """
        从 SAM checkpoint 里把 image_encoder 的权重加载到 encoder 中。
        只对匹配的层加载，其余（比如输入通道不同的卷积）保留随机初始化。
        """
        state = torch.load(ckpt_path, map_location="cpu")

        # SAM 的 image_encoder.* -> 我们的 encoder.*
        image_enc_state = {
            ".".join(k.split(".")[1:]): v
            for k, v in state.items()
            if k.split(".")[0] == "image_encoder"
        }

        # 如果你用了通道拼接 (in_chans=6)，第一层 conv 需要特殊处理，这里简单跳过
        if in_chans != 3:
            for k in list(image_enc_state.keys()):
                if "patch_embed.seq.0.c.weight" in k:
                    image_enc_state.pop(k)

        missing, unexpected = self.encoder.load_state_dict(
            image_enc_state, strict=False
        )
        print("[CDDeLightBackbone] Loaded SAM encoder ckpt.")
        if missing:
            print("  missing keys:", len(missing))
        if unexpected:
            print("  unexpected keys:", len(unexpected))

    def _build_input(self, img_t1: torch.Tensor, img_t2: torch.Tensor) -> torch.Tensor:
        if self.use_diff:
            # 差分：t2 - t1，仍然是 3 通道
            x = img_t2 - img_t1
        else:
            # 通道拼接：6 通道
            x = torch.cat([img_t1, img_t2], dim=1)
        return x

    def forward(self,img_t1,gt_mask):
        """
        img_t1, img_t2: [B, 3, H, W] 两个时相的图像（已对齐、已归一化）
        gt_mask:        [B, 1, H, W] 或 [B, H, W] 的 change mask (0/1)，可选
        """
        #x = self._build_input(img_t1, img_t2)
        x = img_t1

        # 1. DC-Encoder
        #    现在 Attention 已经不再使用 domain_seq，这里统一传 0
        feat = self.encoder(x, num_domain=0)          

        # 2. Patch Generator
        patch_logit = self.patch_decoder(feat)        

        # 3. Dense Prompt
        prob_map = torch.sigmoid(patch_logit)         
        prob_up = F.interpolate(
            prob_map, scale_factor=2, mode="bilinear", align_corners=False
        )                                             
        patch_feat = self.dense_prompter(prob_up)     

        
        # 4. (可选) patch-level BCE 损失 L_SPPG
        loss_sppg = None
        if gt_mask is not None:
            if gt_mask.dim() == 3:
                gt_mask = gt_mask.unsqueeze(1)        # [B,1,H,W]

            # 下采样 GT 做 patch 标签: max-pool 32x32
            gt_patch = F.max_pool2d(
                gt_mask.float(),
                kernel_size=self.patch_pool_ks,
                stride=self.patch_pool_ks,
            )                                         # [B,1,32,32]
            gt_patch = (gt_patch > 0.5).float()

            loss_sppg = F.binary_cross_entropy_with_logits(
                patch_logit, gt_patch
            )
        
        return patch_logit,loss_sppg


#fusion
class CROMAMBA(nn.Module):
    def __init__(self, d_model, d_state=24, d_conv=3, expand=1, dt_rank='auto', bias=False, ):
        super(CROMAMBA, self).__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.d_model * self.expand)
        self.d_conv = d_conv
        self.dt_rank = 24
        # new
        self.down = nn.Conv2d(in_channels=2*64,out_channels=64,kernel_size=1)
        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=False)
        self.act = nn.SiLU()
        self.conv2d = nn.Conv2d(in_channels=4*expand, out_channels=4*expand, groups=4*expand, bias=True,
                                kernel_size=d_conv, padding=(d_conv - 1) // 2)
        self.x_proj = [
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False)
            for _ in range(4)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj
        self.A_logs, self.Ds, self.dt_projs_weight, self.dt_projs_bias = mamba_init.init_dt_A_D(
            self.d_state, self.dt_rank, self.d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
            dt_init_floor=1e-4, k_group=4,
        )
        self.out_norm = nn.LayerNorm(64*self.expand)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)
        # pan
        self.in_proj_pan = nn.Linear(self.d_model, self.d_inner, bias=False)
        self.conv2d_pan = nn.Conv2d(in_channels=4*expand, out_channels=4*expand, groups=4*expand, bias=True,
                                    kernel_size=d_conv, padding=(d_conv - 1) // 2)
        self.x_proj_pan = [
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False)
            for _ in range(4)
        ]
        self.x_proj_weight_pan = nn.Parameter(torch.stack([t.weight for t in self.x_proj_pan], dim=0))
        del self.x_proj_pan
        self.A_logs_pan, self.Ds_pan, self.dt_projs_weight_pan, self.dt_projs_bias_pan = mamba_init.init_dt_A_D(
            self.d_state, self.dt_rank, self.d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
            dt_init_floor=1e-4, k_group=4,
        )
        self.out_proj_pan = nn.Linear(self.d_inner, self.d_model, bias=bias)

        self.patch_ms = nn.Sequential(
            nn.Conv2d(in_channels=4*expand, out_channels=64*expand, kernel_size=4, stride=4, bias=True),
            nn.BatchNorm2d(64*expand))
        self.patch_pan = nn.Sequential(
            nn.Conv2d(in_channels=4*expand, out_channels=64*expand, kernel_size=4, stride=4, bias=True),
            nn.BatchNorm2d(64*expand))

    def forward(self, x_in, pan_in,C_in):
        # ms
        b, p, q, d = x_in.shape
        z = self.in_proj(x_in)
        z = self.act(z)
        x_ = x_in.reshape(b, 16, 16, 4*self.expand, 4, 4).permute(0, 3, 1, 4, 2, 5).reshape(b, 4*self.expand, 64, 64)

        x_ = self.conv2d(x_) 
        x_ = self.act(x_)
        x = self.patch_ms(x_) 
        
        x = x + C_in.permute(0,3,1,2)
        
        x_proj_bias = getattr(self, "x_proj_bias", None)
        R, N = self.dt_rank, self.d_state
        x_hwwh = torch.stack([x.view(b, 64*self.expand, 256), torch.transpose(x, dim0=2, dim1=3).contiguous().view(b, 64*self.expand, 256)],
                             dim=1).view(b, 2, 64*self.expand, 256)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # b,k,d,l
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)

        xs = xs.view(b, 64*self.expand * 4, 256)  # (b, k * d, l)
        dts = dts.contiguous().view(b, -1, 256)  # (b, k * d, l)
        Bs = Bs.contiguous()  # (b, k, d_state, l)
        Cs = Cs.contiguous()  # (b, k, d_state, l)
        As = -self.A_logs.float().exp()  # (k * d, d_state)
        Ds = self.Ds.float()  # (k * d)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

        # pan
        z1 = self.in_proj_pan(pan_in)
        z1 = self.act(z1)

        x1_ = pan_in.reshape(b, 16, 16, 4*self.expand, 4, 4).permute(0, 3, 1, 4, 2, 5).reshape(b, 4*self.expand, 64, 64)
        x1_ = self.conv2d_pan(x1_)  # B,128,64,64
        x1_ = self.act(x1_)
        x1 = self.patch_pan(x1_)  # B,16,16,128

        x1 = x1 + C_in.permute(0,3,1,2)
        
        x_proj_bias_pan = getattr(self, "x_proj_bias_pan", None)
        x_hwwh_pan = torch.stack(
            [x1.view(b, 64*self.expand, 256), torch.transpose(x1, dim0=2, dim1=3).contiguous().view(b, 64*self.expand, 256)], dim=1).view(b,
                                                                                                                    2,
                                                                                                                    64*self.expand,
                                                                                                                    256)
        xs1 = torch.cat([x_hwwh_pan, torch.flip(x_hwwh_pan, dims=[-1])], dim=1)  # b,k,d,l
        x_dbl1 = torch.einsum("b k d l, k c d -> b k c l", xs1, self.x_proj_weight_pan)
        dts1, Bs1, Cs1 = torch.split(x_dbl1, [R, N, N], dim=2)
        dts1 = torch.einsum("b k r l, k d r -> b k d l", dts1, self.dt_projs_weight_pan)
        xs1 = xs1.view(b, 64*self.expand * 4, 256)  # (b, k * d, l)
        dts1 = dts1.contiguous().view(b, -1, 256)  # (b, k * d, l)
        Bs1 = Bs1.contiguous()  # (b, k, d_state, l)
        Cs1 = Cs1.contiguous()  # (b, k, d_state, l)
        As1 = -self.A_logs_pan.float().exp()  # (k * d, d_state)
        Ds1 = self.Ds_pan.float()  # (k * d)
        dt_projs_bias_pan = self.dt_projs_bias_pan.float().view(-1)  # (k * d)

        # ms
        out_y = []
        for i in range(4):
            yi = selective_scan_fn(
                xs.view(b, 4, -1, 256)[:, i], dts1.view(b, 4, -1, 256)[:, i],
                As1.view(4, -1, N)[i], Bs1[:, i].unsqueeze(1), Cs1[:, i].unsqueeze(1), Ds1.view(4, -1)[i],
                delta_bias=dt_projs_bias_pan.view(4, -1)[i],
                delta_softplus=True,
            ).view(b, -1, 256)
            out_y.append(yi)
        out_y = torch.stack(out_y, dim=1)
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(b, 2, -1, 256)
        wh_y = torch.transpose(out_y[:, 1].view(b, -1, 16, 16), dim0=2, dim1=3).contiguous().view(b, -1, 256)
        invwh_y = torch.transpose(inv_y[:, 1].view(b, -1, 16, 16), dim0=2, dim1=3).contiguous().view(b, -1, 256)
        y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y
        y = y.transpose(dim0=1, dim1=2).contiguous()  # (B, 256, 128)
        y = self.out_norm(y).view(b, 16, 16, -1)
        
        y = y + C_in
        
        y = y * z
        out = self.out_proj(y)

        # pan
        out_y_pan = []
        for j in range(4):
            yi_pan = selective_scan_fn(
                xs1.view(b, 4, -1, 256)[:, j], dts.view(b, 4, -1, 256)[:, j],
                As.view(4, -1, N)[j], Bs[:, j].unsqueeze(1), Cs[:, j].unsqueeze(1), Ds.view(4, -1)[j],
                delta_bias=dt_projs_bias.view(4, -1)[j],
                delta_softplus=True,
            ).view(b, -1, 256)
            out_y_pan.append(yi_pan)
        out_y_pan = torch.stack(out_y_pan, dim=1)
        inv_y_pan = torch.flip(out_y_pan[:, 2:4], dims=[-1]).view(b, 2, -1, 256)
        wh_y_pan = torch.transpose(out_y_pan[:, 1].view(b, -1, 16, 16), dim0=2, dim1=3).contiguous().view(b, -1, 256)
        invwh_y_pan = torch.transpose(inv_y_pan[:, 1].view(b, -1, 16, 16), dim0=2, dim1=3).contiguous().view(b, -1, 256)
        y_pan = out_y_pan[:, 0] + inv_y_pan[:, 0] + wh_y_pan + invwh_y_pan
        y_pan = y_pan.transpose(dim0=1, dim1=2).contiguous()  # (B, 256, 128)
        y_pan = self.out_norm(y_pan).view(b, 16, 16, -1)
        y_pan = y_pan * z1
        
        y_pan = y_pan + C_in
        

        out_pan = self.out_proj_pan(y_pan)

        return out, out_pan

class R2(nn.Module): 
    def __init__(self):
        super(R2, self).__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_channels=1, out_channels=64, kernel_size=2,stride=2), Permute(0, 2, 3, 1),
            nn.LayerNorm(64)
            ) 

    def forward(self, x):

        return self.net(x)

class Cromamba(nn.Module):  # in:B,16,16,64  out:B,16,16,64
    def __init__(self):
        super(Cromamba, self).__init__()
        self.norm = nn.LayerNorm(64)
        self.cromamba = CROMAMBA(64) 
        self.mlp_ms = nn.Sequential(nn.Linear(64, 64 * 4), nn.GELU(), nn.Linear(64 * 4, 64))
        self.mlp_pan = nn.Sequential(nn.Linear(64, 64 * 4), nn.GELU(), nn.Linear(64 * 4, 64))
        self.down = nn.Conv2d(in_channels=64 * 2, out_channels=64, kernel_size=1)

    def forward(self, ms_in, pan_in,C_in): 
        ms_, pan_ = self.cromamba(self.norm(ms_in), self.norm(pan_in),self.norm(C_in) )
        msc_, panc_ = ms_ + ms_in, pan_ + pan_in #[B,16,16,64] [B,16,16,64]

        msc_ = msc_ + C_in
        msc = msc_ + self.mlp_ms(self.norm(msc_)) 
        msc = msc + C_in
        
        panc_ = panc_ + C_in
        panc = panc_ + self.mlp_pan(self.norm(panc_))
        panc = panc + C_in


        return msc.permute(0, 3, 1, 2), panc.permute(0, 3, 1, 2)

class Scanms(nn.Module): 
    def __init__(self):
        super(Scanms, self).__init__()
        self.scan_ms1 = nn.Sequential(
            nn.Conv2d(in_channels=96, out_channels=64, kernel_size=4, stride=4, bias=True), Permute(0, 2, 3, 1),
            nn.LayerNorm(64))
        self.scan_ms2 = nn.Sequential(
            nn.Conv2d(in_channels=96, out_channels=64, kernel_size=2, stride=2, bias=True), Permute(0, 2, 3, 1),
            nn.LayerNorm(64))
        self.scan_ms3 = nn.Sequential(
            nn.Conv2d(in_channels=96, out_channels=64, kernel_size=1, stride=1, bias=True), Permute(0, 2, 3, 1),
            nn.LayerNorm(64))
        self.scan_ms4 = nn.Sequential(
            nn.ConvTranspose2d(in_channels=96, out_channels=64, kernel_size=2, stride=2, bias=True), Permute(0, 2, 3, 1),
            nn.LayerNorm(64))
    def forward(self, ms_in):
        _,_,h,w = ms_in.shape
        if h == 64:
            ms_patch = self.scan_ms1(ms_in) #[B,16,16,64]
        elif h == 32:
            ms_patch = self.scan_ms2(ms_in) #[B,16,16,64]
        elif h == 16:
            ms_patch = self.scan_ms3(ms_in) #[B,16,16,64]
        elif h == 8:
            ms_patch = self.scan_ms4(ms_in) #[B,16,16,64]
        return ms_patch


class Convert(nn.Module): 
    def __init__(self):
        super(Convert, self).__init__()
        self.net1 = nn.ConvTranspose2d(in_channels=128, out_channels=96, kernel_size=4,stride=4)
        self.net2 = nn.ConvTranspose2d(in_channels=128, out_channels=96, kernel_size=2,stride=2)
        self.net3 = nn.Conv2d(in_channels=128, out_channels=96, kernel_size=1,stride=1)
        self.net4 = nn.Conv2d(in_channels=128, out_channels=96, kernel_size=2,stride=2)
            
    def forward(self, ms_in,h):
        if h == 64:
            out = self.net1(ms_in) #[B,96,64,64]
        elif h == 32:
            out = self.net2(ms_in) #[B,96,32,32]
        elif h == 16:
            out = self.net3(ms_in) #[B,96,16,16]
        elif h == 8:
            out = self.net4(ms_in) ##[B,96,8,8]

        return out


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        self.upms = upms()
        self.R1 = R1()
        self.R2 = R2()
        self.scan_ms = Scanms()
        self.scan_pan = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=16, stride=16, bias=True), Permute(0, 2, 3, 1),
            nn.LayerNorm(64))
        self.cromamba = Cromamba()
        self.convert = Convert()

    def forward(self, ms_in, pan_in,C):
        #ms = self.upms(ms_in) 
        #pan = self.R1(pan_in) 
        _,_,h,w = ms_in.shape
        
        ms_patch = self.scan_ms(ms_in) #[B,16,16,64]
        pan_patch = self.scan_pan(pan_in) #[B,16,16,64]

        C = self.R2(C) #[B,16,16,64]
        msc1, panc1 = self.cromamba(ms_patch, pan_patch,C) #[B,64,16,16] [B,64,16,16]
        
        out = torch.cat([msc1, panc1], dim=1) #[B,128,16,16]
        out = self.convert(out,h) #[B,96,h,w]
        #msc1 = torch.fft.rfft(msc1)
        #panc1 = torch.fft.rfft(panc1)
        #out = msc1 * panc1
        #out = torch.fft.irfft(out)

        return out

#decoder
class Predector(nn.Module):
    def __init__(self):
        super(Predector, self).__init__()
        self.seq_len = 96
        self.pred_len = 96
        self.enc_in = 16 * 16
        self.exeprt_num = 3
        self.dropout = 0.1

        self.block = Block(self.seq_len, self.pred_len, self.enc_in, self.dropout)
        self.moe = FreqDecompMoE(self.exeprt_num, self.seq_len)

    def forward(self, x):
        b,c,h,w = x.shape
        x = x.view(b,c,h*w)

        x, _, _ = self.moe(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        prediction = self.block(x)[:, self.seq_len:self.pred_len + self.seq_len]

        return prediction.view(b, -1, h, w)

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
            nn.ReLU6()
        )

class Decoder(nn.Module):
    def __init__(self,decode_channels=96,dropout=0.1,num_classes=1):
        super(Decoder, self).__init__()
        self.fuseFeature = FDMM(in_ch=3 * decode_channels, out_ch=decode_channels)
        self.align1 = MMF()
        self.align2 = MMF()
        self.down = nn.Conv2d(in_channels=2*decode_channels,out_channels=decode_channels,kernel_size=1)
        self.segmentation_head = nn.Sequential(ConvBNReLU(decode_channels, decode_channels),
                                               nn.Dropout2d(p=dropout, inplace=True),
                                               nn.Conv2d(decode_channels, num_classes, kernel_size=1))
        self.pred1 = Predector()
        self.pred2 = Predector()
        self.pred3 = Predector()
        self.pred4 = Predector()
    def forward(self, D1,D2,D3,D4,change_channel):

        res1 = self.pred1(D1)
        res2 = self.pred2(D2)
        res3 = self.pred3(D3)
        res4 = self.pred4(D4)

        res1h, res1w = res1.size()[-2:]
        res2 = F.interpolate(res2, size=(res1h, res1w), mode='bicubic', align_corners=False)
        res3 = F.interpolate(res3, size=(res1h, res1w), mode='bicubic', align_corners=False)
        res4 = F.interpolate(res4, size=(res1h, res1w), mode='bicubic', align_corners=False)
    
        middleres = torch.cat([res2, res3, res4], dim=1)

        fusefeature_L, fusefeature_H = self.fuseFeature(middleres)
        fusefeature_L = F.interpolate(fusefeature_L, size=(res1h, res1w), mode='bicubic', align_corners=False)
        fusefeature_H = F.interpolate(fusefeature_H, size=(res1h, res1w), mode='bicubic', align_corners=False)

        fusefeature_L = self.align1(fusefeature_L, change_channel)
        fusefeature_H = self.align2(fusefeature_H, res1)

        res = torch.cat([fusefeature_H, fusefeature_L],dim=1)

        middleres = self.down(res)

        res = self.segmentation_head(middleres)

        x = F.interpolate(res, size=(256,256), mode='bilinear', align_corners=False)

        return x

class ImageSegmentation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        #LGFFM
        self.baseline = LGFFM('LGFFM/pretrained_model/sam2_hiera_large.pt')

        #CVNet: 直接加载 ViT-B-16-SigLIP-256 官方预训练权重（Hugging Face timm/ViT-B-16-SigLIP-256）
        # model, _, _ = open_clip.create_model_and_transforms('hf-hub:timm/ViT-B-16-SigLIP-256')



        # 1. 创建模型架构和数据变换（仅创建结构，不加载权重）
        model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            'ViT-B-16-SigLIP-256',  # 指定模型架构，对应SigLIP-256的基础架构
            pretrained=None  # 不加载在线权重
        )

        # 2. 定义本地模型权重路径
        local_checkpoint_path = "./Image-segmentation/CVNet/pretrained_model/open_clip_pytorch_model.bin"

        # 3. 加载本地权重并加载到模型
        try:
            # 加载本地权重文件
            checkpoint = torch.load(local_checkpoint_path, map_location='cuda')  # 先加载到CPU避免GPU内存问题
            
            # 处理权重字典（兼容不同格式的权重文件）
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
            
            # 将权重加载到模型
            model.load_state_dict(state_dict, strict=False)  # strict=False兼容少量键名差异
            model.eval()  # 设置为评估模式
            print(f"成功从本地加载模型: {local_checkpoint_path}")

        except FileNotFoundError:
            print(f"错误：未找到本地模型文件，请检查路径: {local_checkpoint_path}")
        except Exception as e:
            print(f"加载模型时出错: {str(e)}")

        # 4. 使用示例（可选）
        # image = preprocess_val(Image.open("your_image.jpg")).unsqueeze(0)
        # text = open_clip.tokenize(["your text prompt"])
        # with torch.no_grad():
        #     image_features = model.encode_image(image)
        #     text_features = model.encode_text(text)



        #PROMPTOR   
        visual_clip = model.visual.trunk
        self.CVNet=PromotVisionTransformer()
        self.CVNet.load_parent_params(visual_clip)
        
        #Delight_sam
        self.delight_sam = CDDeLightBackbone()

        #DASF
        self.fusion1 = Net()
        self.fusion2 = Net()
        self.fusion3 = Net()
        self.fusion4 = Net()

        #FreqMoE
        self.decoder = Decoder()
        

    def forward(self,x,gt_mask):
        # x:[B,3,256,256] gt_mask:[B,3,256,256]
        # encode
        A = self.CVNet(x) #[B,1,256,256]
        B1,B2,B3,B4,change_channel = self.baseline(x) #[B,96,64,64], [B,96,32,32], [B,96,16,16], [B,96,8,8] [B,96,64,64]
        C,loss_sppg = self.delight_sam(x,gt_mask) #[B,1,8,8] []
  
        # fusion
        D1 = self.fusion1(B1,A,C) #[B,96,64,64]
        D2 = self.fusion2(B2,A,C) #[B,96,32,32]
        D3 = self.fusion3(B3,A,C) #[B,96,16,16]
        D4 = self.fusion4(B4,A,C) #[B,96,8,8]

        #decode
        out = self.decoder(D1,D2,D3,D4,change_channel) #[B,1,256,256]

        return out,loss_sppg


if __name__ == '__main__':
    model = ImageSegmentation().cuda()
    x = torch.randn(3, 3, 256, 256).cuda()
    gt_mask = torch.randn(3,1, 256, 256).cuda()
    pred,loss_sppg = model(x,gt_mask)
    #print(pred.shape,loss_sppg.item())
