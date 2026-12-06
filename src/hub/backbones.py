# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import os

import torch

from src.utils.checkpoint_loader import load_weights

VJEPA_BASE_URL = "https://dl.fbaipublicfiles.com/vjepa2"

# for testing
# VJEPA_BASE_URL = "http://localhost:8300"

ARCH_NAME_MAP = {
    "vit_large": ("vit_large", "vitl"),
    "vit_huge": ("vit_huge", "vith"),
    "vit_giant": ("vit_giant_xformers", "vitg"),
    "vit_ac_giant": ("vit_giant_xformers", "vjepa2-ac-vitg"),
    "vit_giant_384": ("vit_giant_xformers", "vitg-384"),
}

# sha256 of each released checkpoint under VJEPA_BASE_URL. A file that does not match is never loaded.
WEIGHT_SHA256 = {
    "vitl": "5346856ec9df69487fe72a25bf2632aaa8112df33fb67708e3f7374edc1f7012",
    "vith": "2f18bab855c310d75fac12bfdb64f2dc2e2e048979f3fb9312c1d97a713b33cd",
    "vitg": "67129f011434e605d894e69f2c8e13d9db118deabe59d54bf6e0fa62c2c5cb8e",
    "vjepa2-ac-vitg": "0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b",
    "vitg-384": "45841f4da668bf950671e7632bc2b7b54f0b36fc40da812a411d78fe93b3e7e7",
}


def _load_pretrained_state_dict(model_file):
    expected_sha256 = WEIGHT_SHA256[model_file]
    checkpoint_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    cached_file = os.path.join(checkpoint_dir, f"{model_file}.pt")
    if not os.path.exists(cached_file):
        os.makedirs(checkpoint_dir, exist_ok=True)
        url = VJEPA_BASE_URL + f"/{model_file}.pt"
        torch.hub.download_url_to_file(url, cached_file, hash_prefix=expected_sha256)
    # Hash and load through one handle so the verified bytes are the ones unpickled.
    with open(cached_file, "rb") as f:
        sha256 = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha256.update(chunk)
        if sha256.hexdigest() != expected_sha256:
            raise RuntimeError(
                f"{cached_file} does not match the pinned sha256 for {model_file}.pt; delete it and retry"
            )
        f.seek(0)
        return load_weights(f, map_location="cpu")


def _clean_backbone_key(state_dict):
    for key, val in state_dict.copy().items():
        _ = state_dict.pop(key)
        key = key.replace("module.", "")
        key = key.replace("backbone.", "")
        state_dict[key] = val
    return state_dict


def _make_vjepa2_ac_model(
    *,
    model_name: str = "vit_ac_giant",
    img_size=256,
    patch_size=16,
    tubelet_size=2,
    num_frames=64,
    pretrained: bool = True,
    **kwargs,
):
    from ..models import ac_predictor as vit_ac_predictor
    from ..models import vision_transformer as vit_encoder

    vit_encoder_kwargs = dict(
        patch_size=patch_size,
        img_size=(img_size, img_size),
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
    )
    vit_encoder_kwargs.update(**kwargs)

    arch_name = ARCH_NAME_MAP[model_name][0]
    encoder = vit_encoder.__dict__[arch_name](**vit_encoder_kwargs)

    vit_predictor_kwargs = dict(
        img_size=(img_size, img_size),
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        embed_dim=encoder.embed_dim,
    )
    vit_predictor_kwargs.update(**kwargs)

    predictor = vit_ac_predictor.__dict__["vit_ac_predictor"](**vit_predictor_kwargs)

    if pretrained:
        state_dict = _load_pretrained_state_dict(ARCH_NAME_MAP[model_name][-1])
        encoder_state_dict = _clean_backbone_key(state_dict["encoder"])
        encoder.load_state_dict(encoder_state_dict, strict=False)
        predictor_state_dict = _clean_backbone_key(state_dict["predictor"])
        predictor.load_state_dict(predictor_state_dict, strict=True)

    return encoder, predictor


def _make_vjepa2_model(
    *,
    model_name: str = "vit_large",
    img_size=256,
    patch_size=16,
    tubelet_size=2,
    num_frames=64,
    pretrained: bool = True,
    **kwargs,
):
    from ..models import predictor as vit_predictor
    from ..models import vision_transformer as vit_encoder

    vit_encoder_kwargs = dict(
        patch_size=patch_size,
        img_size=(img_size, img_size),
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
    )
    vit_encoder_kwargs.update(**kwargs)

    arch_name = ARCH_NAME_MAP[model_name][0]
    encoder = vit_encoder.__dict__[arch_name](**vit_encoder_kwargs)

    vit_predictor_kwargs = dict(
        img_size=(img_size, img_size),
        patch_size=patch_size,
        use_mask_tokens=True,
        embed_dim=encoder.embed_dim,
        predictor_embed_dim=384,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        depth=12,
        num_heads=12,
        num_mask_tokens=10,
        use_rope=True,
        uniform_power=False,
        use_sdpa=True,
        use_silu=False,
        wide_silu=True,
    )
    vit_predictor_kwargs.update(**kwargs)

    predictor = vit_predictor.__dict__["vit_predictor"](**vit_predictor_kwargs)

    if pretrained:
        state_dict = _load_pretrained_state_dict(ARCH_NAME_MAP[model_name][-1])
        encoder_state_dict = _clean_backbone_key(state_dict["encoder"])
        encoder.load_state_dict(encoder_state_dict, strict=False)  # state_dict has pos_embed but we use RoPE
        predictor_state_dict = _clean_backbone_key(state_dict["predictor"])
        predictor.load_state_dict(predictor_state_dict, strict=False)  # state_dict has pos_embed but we use RoPE

    return encoder, predictor


def vjepa2_vit_large(*, pretrained: bool = True, **kwargs):
    """
    VJEPA 2 ViT-Large model
    """
    return _make_vjepa2_model(model_name="vit_large", img_size=256, pretrained=pretrained, **kwargs)


def vjepa2_vit_huge(*, pretrained: bool = True, **kwargs):
    """
    VJEPA 2 ViT-Huge model
    """
    return _make_vjepa2_model(model_name="vit_huge", img_size=256, pretrained=pretrained, **kwargs)


def vjepa2_vit_giant(*, pretrained: bool = True, **kwargs):
    """
    VJEPA 2 ViT-giant model
    """
    return _make_vjepa2_model(model_name="vit_giant", img_size=256, pretrained=pretrained, **kwargs)


def vjepa2_vit_giant_384(*, pretrained: bool = True, **kwargs):
    """
    VJEPA 2 ViT-giant-384 model
    """
    return _make_vjepa2_model(model_name="vit_giant_384", img_size=384, pretrained=pretrained, **kwargs)


def vjepa2_ac_vit_giant(*, pretrained: bool = True, **kwargs):
    """
    VJEPA 2-AC ViT-giant model
    """
    return _make_vjepa2_ac_model(model_name="vit_ac_giant", img_size=256, pretrained=pretrained, **kwargs)
