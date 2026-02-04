import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from .head import CenterPredictor
from .beit.beit3 import BEIT3
from .lora import LinearWithLoRA 
from .lora.merge import lora_merge_state_dict
from typing import Tuple, List, Optional, Mapping, Any
from collections import OrderedDict

def find_all_frozen_nn_linear_names(model):
    cls = nn.Linear
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls) and not module.weight.requires_grad:
            lora_module_names.add(name)

    return list(lora_module_names)


def apply_lora(model: nn.Module, lora_module_names: List[str],
               lora_r: int, lora_alpha: float,
               lora_dropout: float = 0.0, use_rslora: bool = False, lora_init_method: str = 'bert'):
    for lora_module_name in lora_module_names:
        tokens = lora_module_name.split('.')
        parent_module_name = '.'.join(tokens[:-1])
        module_name = tokens[-1]
        parent_module = model.get_submodule(parent_module_name)
        setattr(parent_module, module_name, LinearWithLoRA(getattr(parent_module, module_name), lora_r, lora_alpha,
                                                               lora_dropout, use_rslora, lora_init_method))


class OneSVG(nn.Module):
    def __init__(self,cfg):
        super().__init__()

        self.backbone=BEIT3(
            img_size=cfg.input_size,
            patch_size=cfg.patch_size,
            vit_type=cfg.vit_type,
            pretrain=cfg.pretrain,
            flash_attention=cfg.flash_attention,
        )
        
        self.lora_alpha = cfg.lora.alpha
        self.use_rslora = cfg.lora.use_rslora

        for param_name, param in self.backbone.named_parameters():
            param.requires_grad = False

        for block in self.backbone.beit3.encoder.layers:
            linear_names = find_all_frozen_nn_linear_names(block)
            if not cfg.lora.target_modules.q:
                linear_names = [name for name in linear_names if 'q_proj' not in name]
            if not cfg.lora.target_modules.k:
                linear_names = [name for name in linear_names if 'k_proj' not in name]
            if not cfg.lora.target_modules.v:
                linear_names = [name for name in linear_names if 'v_proj' not in name]
            if not cfg.lora.target_modules.o:
                linear_names = [name for name in linear_names if 'out_proj' not in name]
            
            if not cfg.lora.target_modules.mlp:
                linear_names = [name for name in linear_names if 'ffn' not in name]
            apply_lora(block, linear_names, cfg.lora.r, cfg.lora.alpha, cfg.lora.dropout, cfg.lora.use_rslora,
                    cfg.lora.init_method)
            
        reg_dim = self.backbone.embed_dim
        self.feat_sz=cfg.input_size//cfg.patch_size

        self.bbox_embed = CenterPredictor(inplanes=reg_dim, channel=256,
                                      feat_sz=cfg.input_size//cfg.patch_size, stride=cfg.patch_size)


    def forward(self, img, word, mask=None, merge=True):
        B=img.shape[0]
        net_input = img.clone()
        pad_mask = (word == 1)

        output = self.backbone(net_input, word, pad_mask)
        last_feature = output[-1]

        vis_feature=last_feature[:, 1:]        
        vis_feature = vis_feature.view(B,self.feat_sz,self.feat_sz,self.backbone.embed_dim).permute(0,3,1,2)
        score_map_ctr, pred_box, size_map, offset_map = self.bbox_embed(vis_feature)

        return score_map_ctr, pred_box

    def state_dict(self, **kwargs):
        state_dict = super().state_dict(**kwargs)
        prefix = kwargs.get('prefix', '')

        for key in list(state_dict.keys()):
            name = key[len(prefix):]  
            try:
                param = self.get_parameter(name)
            except AttributeError:
                continue
            if not param.requires_grad:
                state_dict.pop(key)

        if self.lora_alpha != 1.:
            state_dict[prefix + 'lora_alpha'] = torch.as_tensor(self.lora_alpha)
            state_dict[prefix + 'use_rslora'] = torch.as_tensor(self.use_rslora)
        return state_dict

