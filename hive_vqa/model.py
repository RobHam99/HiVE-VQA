import torch
import torch.nn as nn

from hive_vqa.vjepa.vision_transformer import vit_large, vit_base


class HiVEVQA(nn.Module):
    def __init__(self, encoder, emb_dim, out_layers):
        super().__init__()
        self.tubelet_size = 2
        self.patch_size = 16
        self.emb_dim = emb_dim
        
        self.encoder = encoder

        total_channels = self.emb_dim * len(out_layers)
        
        self.layer_projection = nn.Sequential(
            nn.Conv3d(total_channels, 512, kernel_size=1, bias=False),
            nn.BatchNorm3d(512),
            nn.ReLU(inplace=True)
        )
        self.conv3d = nn.Sequential(
            nn.Conv3d(512, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1))
        )
        self.regressor = nn.Sequential(
            nn.Linear(256, 128), 
            nn.ReLU(inplace=True), 
            nn.Linear(128, 1)
        )


    def forward(self, video_tensor):
        B, C, T, H, W = video_tensor.shape
        features = self.encoder(video_tensor)

        # concatenate features from all layers and rearrange into 3d grid
        features = torch.stack(features, dim=1)
        N, D = features.shape[1], features.shape[-1]
        feature_grid = features.view(B, N, T//self.tubelet_size, H//self.patch_size, W//self.patch_size, D).permute(0, 1, -1, 2, 3, 4).contiguous()
        x = feature_grid.view(B, N * D, T//self.tubelet_size, H//self.patch_size, W//self.patch_size)
        # apply spatio-temporal feature fusion network
        x = self.layer_projection(x)
        x = self.conv3d(x).view(B, -1)
        score = self.regressor(x).squeeze(1)
        return score

       
def hive_vqa_b(img_size=384, num_frames=16, custom_out_layers=None):
    """
    Constructs the HiVE-VQA-B model with a ViT-Base backbone and specified output layers. 
    If custom_out_layers is not provided, defaults to [2, 5, 8, 11].
    """
    out_layers = custom_out_layers if custom_out_layers is not None else [2, 5, 8, 11]
    encoder = vit_base(
        img_size=img_size, 
        patch_size=16, 
        num_frames=num_frames,
        tubelet_size=2, 
        use_rope=True,
        out_layers=out_layers
    )
    return HiVEVQA(encoder=encoder, emb_dim=768, out_layers=out_layers)



def hive_vqa_l(img_size=384, num_frames=16, custom_out_layers=None):
    """
    Constructs the HiVE-VQA-L model with a ViT-Large backbone and specified output layers. 
    If custom_out_layers is not provided, defaults to [5, 11, 17, 23].
    """
    out_layers = custom_out_layers if custom_out_layers is not None else [5, 11, 17, 23]
    encoder = vit_large(
        img_size=img_size, 
        patch_size=16, 
        num_frames=num_frames,
        tubelet_size=2, 
        use_rope=True,
        out_layers=out_layers
    )
    return HiVEVQA(encoder=encoder, emb_dim=1024, out_layers=out_layers)


def build_model(cfg):
    """
    Constructs the model selected by cfg.model.type ('hive_vqa_b' or 'hive_vqa_l').
    """
    if cfg.model.type == "hive_vqa_b":
        return hive_vqa_b(
            num_frames=cfg.data.num_frames,
            img_size=cfg.data.img_size,
            custom_out_layers=cfg.model.custom_out_layers
        )
    elif cfg.model.type == "hive_vqa_l":
        return hive_vqa_l(
            num_frames=cfg.data.num_frames,
            img_size=cfg.data.img_size,
            custom_out_layers=cfg.model.custom_out_layers
        )
    raise ValueError(f"Unknown model type '{cfg.model.type}' (expected 'hive_vqa_b' or 'hive_vqa_l')")