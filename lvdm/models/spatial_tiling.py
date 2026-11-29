import torch


def _intervals(n, tile, overlap):
    """(start, end) pairs covering [0, n) with tiles of length `tile` and the given overlap."""
    if n <= tile:
        return [(0, n)]
    starts = list(range(0, n - tile, tile - overlap))
    starts.append(n - tile)
    return [(s, s + tile) for s in starts]


def _ramp(length, left, right, device):
    """1D blend weights: linear ramps over the overlaps shared with the neighbouring tiles."""
    w = torch.ones(length, device=device)
    if left > 0:
        w[:left] = torch.arange(1, left + 1, device=device, dtype=torch.float32) / (left + 1)
    if right > 0:
        w[length - right:] = torch.arange(right, 0, -1, device=device, dtype=torch.float32) / (right + 1)
    return w


@torch.no_grad()
def decode_spatially_tiled(first_stage_model, z, timesteps, ref_context=None, tile=24, overlap=8):
    """Decode a video latent in overlapping spatial tiles, keeping all frames together.

    Splitting along the frame axis breaks the temporal mixing layers of the VideoDecoder,
    which only see frames inside one chunk. Here every tile contains all `timesteps` frames,
    so temporal mixing stays intact. Tiles are blended with linear ramps over the overlap.

    z: (b*t, c, h, w) latent, `timesteps` = t
    ref_context: list of (b, c, 2, h_l, w_l) tensors, one per decoder level; cropped per tile
    tile, overlap: sizes in latent pixels
    """
    H, W = z.shape[-2:]
    y_iv = _intervals(H, tile, overlap)
    x_iv = _intervals(W, tile, overlap)

    acc = None
    wsum = None
    f = None
    for iy, (y0, y1) in enumerate(y_iv):
        for ix, (x0, x1) in enumerate(x_iv):
            ctx = None
            if ref_context:
                ctx = []
                for c in ref_context:
                    sy = c.shape[-2] / H
                    sx = c.shape[-1] / W
                    ctx.append(c[..., round(y0 * sy):round(y1 * sy), round(x0 * sx):round(x1 * sx)].contiguous())

            out = first_stage_model.decode(
                z[..., y0:y1, x0:x1].contiguous(), ref_context=ctx, timesteps=timesteps
            )

            if acc is None:
                f = out.shape[-1] // (x1 - x0)  # pixel scale factor of the decoder
                acc = torch.zeros(out.shape[0], out.shape[1], H * f, W * f, dtype=torch.float32, device=out.device)
                wsum = torch.zeros(1, 1, H * f, W * f, dtype=torch.float32, device=out.device)
                out_dtype = out.dtype

            # overlap with the neighbours in latent pixels, converted to output pixels
            left_y = (y_iv[iy - 1][1] - y0) * f if iy > 0 else 0
            right_y = (y1 - y_iv[iy + 1][0]) * f if iy < len(y_iv) - 1 else 0
            left_x = (x_iv[ix - 1][1] - x0) * f if ix > 0 else 0
            right_x = (x1 - x_iv[ix + 1][0]) * f if ix < len(x_iv) - 1 else 0
            wy = _ramp((y1 - y0) * f, left_y, right_y, out.device)
            wx = _ramp((x1 - x0) * f, left_x, right_x, out.device)
            w = wy[:, None] * wx[None, :]

            py0, py1, px0, px1 = y0 * f, y1 * f, x0 * f, x1 * f
            acc[..., py0:py1, px0:px1] += out.float() * w
            wsum[..., py0:py1, px0:px1] += w

    return (acc / wsum.clamp_min(1e-6)).to(out_dtype)
