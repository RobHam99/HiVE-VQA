import torch
import torch.nn.functional as F


def sample_temporally(total_frames, num_fragments=4, fsize_t=8, random_sample=True):
    """
    Split the clip into `num_fragments` contiguous segments and take an
    `fsize_t`-frame window from each. Segment bounds are computed with exact
    integer division so the final segment reaches the last frame.

    Returns a LongTensor of length num_fragments * fsize_t.
    """
    starts = []
    for i in range(num_fragments):
        seg_start = i * total_frames // num_fragments
        seg_end = (i + 1) * total_frames // num_fragments
        span = seg_end - seg_start - fsize_t  # slack inside this segment

        if span < 0:
            # Segment shorter than the window: clamp so we stay in bounds.
            offset = 0
            seg_start = min(seg_start, max(0, total_frames - fsize_t))
        elif random_sample:
            offset = int(torch.randint(span + 1, (1,)))
        else:
            offset = span // 2  # centred window for deterministic eval

        starts.append(seg_start + offset)

    idx = torch.cat([torch.arange(s, s + fsize_t) for s in starts])
    return idx.clamp_(max=total_frames - 1)


def get_spatial_fragments(
    video,
    fragments_h=7,
    fragments_w=7,
    fsize_h=32,
    fsize_w=32,
    random_sample=True,
):
    """
    FAST-VQA spatial fragment sampling.

    The frame is divided into a fragments_h x fragments_w grid of cells. One
    fsize_h x fsize_w patch is cropped from each cell -- at a random position
    within that cell when random_sample is True, otherwise centred -- and the
    patches are stitched into a mosaic that preserves their relative layout.

    Input  : [T, C, H, W]  (uint8 or float; run this *before* the float cast)
    Output : [T, C, fragments_h * fsize_h, fragments_w * fsize_w]
    """
    t, c, h, w = video.shape
    need_h, need_w = fragments_h * fsize_h, fragments_w * fsize_w

    # Upsample if the frame is too small for non-overlapping fragments.
    if h < need_h or w < need_w:
        scale = max(need_h / h, need_w / w)
        video = F.interpolate(
            video.float(),
            scale_factor=scale,
            mode="bilinear",
            align_corners=False,
        )
        t, c, h, w = video.shape

    cell_h, cell_w = h // fragments_h, w // fragments_w

    # Top-left corner of each grid cell, clamped so a full patch always fits.
    grid_h = (torch.arange(fragments_h) * cell_h).clamp(max=h - fsize_h)
    grid_w = (torch.arange(fragments_w) * cell_w).clamp(max=w - fsize_w)

    # Independent offset per cell -- this is the part that makes it a
    # "fragment" sampler rather than a fixed lattice crop.
    slack_h, slack_w = cell_h - fsize_h + 1, cell_w - fsize_w + 1
    if random_sample:
        off_h = torch.randint(max(slack_h, 1), (fragments_h, fragments_w))
        off_w = torch.randint(max(slack_w, 1), (fragments_h, fragments_w))
    else:
        off_h = torch.full((fragments_h, fragments_w), max(slack_h - 1, 0) // 2)
        off_w = torch.full((fragments_h, fragments_w), max(slack_w - 1, 0) // 2)

    # Build absolute row/col indices for the whole mosaic, then gather once.
    hs = (
        grid_h.view(-1, 1, 1, 1)
        + off_h.view(fragments_h, fragments_w, 1, 1)
        + torch.arange(fsize_h).view(1, 1, -1, 1)
    ).clamp_(max=h - 1)
    ws = (
        grid_w.view(1, -1, 1, 1)
        + off_w.view(fragments_h, fragments_w, 1, 1)
        + torch.arange(fsize_w).view(1, 1, 1, -1)
    ).clamp_(max=w - 1)

    # [T, C, fh, fw, fsize_h, fsize_w] -> [T, C, fh*fsize_h, fw*fsize_w]
    out = video[:, :, hs, ws]
    out = out.permute(0, 1, 2, 4, 3, 5).reshape(t, c, need_h, need_w)
    return out
