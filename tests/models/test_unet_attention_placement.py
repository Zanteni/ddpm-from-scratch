from ddpm.models import UNet
from ddpm.models.blocks.attention_block import AttentionBlock


def test_attention_only_at_requested_resolutions():
    # 32px with mults (1, 2, 4): levels at 32, 16, 8. Attention at 16 must
    # appear in the down and up blocks that *work* at 16px, and nowhere else.
    model = UNet(image_size=32, base_channels=16, channel_mults=(1, 2, 4), time_emb_dim=32,
                 num_layers=1, num_groups=4, attn_resolutions=(16,))
    has_attn = lambda block: any(isinstance(m, AttentionBlock) for m in block.attn_blocks)

    assert [has_attn(b) for b in model.down_blocks] == [False, True]   # working at 32, 16
    assert [has_attn(b) for b in model.up_blocks] == [True, False]     # working at 16, 32
