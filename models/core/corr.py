import torch
import torch.nn.functional as F
from einops import rearrange


def bilinear_sampler(img, coords, mode="bilinear", mask=False):
    """Wrapper for grid_sample, uses pixel coordinates"""
    H, W = img.shape[-2:]
    xgrid, ygrid = coords.split([1, 1], dim=-1)
    xgrid = 2 * xgrid / (W - 1) - 1
    if H > 1:
        ygrid = 2 * ygrid/(H - 1) - 1
    img = img.contiguous()
    grid = torch.cat([xgrid, ygrid], dim=-1).contiguous()
    img = F.grid_sample(img, grid, align_corners=True)

    if mask:
        mask = (xgrid > -1) & (ygrid > -1) & (xgrid < 1) & (ygrid < 1)
        return img, mask.float()

    return img


def coords_grid(batch, ht, wd, device):
    coords = torch.meshgrid(
        torch.arange(ht, device=device), torch.arange(wd, device=device), indexing="ij"
    )
    coords = torch.stack(coords[::-1], dim=0).float()
    return coords[None].repeat(batch, 1, 1, 1)


class AAPC:
    """
    Implementation of All-in-All-Pair Correlation.
    """
    def __init__(
        self,
        fmap1,
        fmap2,
        att=None,
        invariant1=None,
        invariant2=None,
        invariant_weight=None,
        descriptor1=None,
        descriptor2=None,
        transport_gate=None,
        candidate_transport=None,
        normalized_weight=None,
        raw_gain_weight=None,
    ):
        self.fmap1 = fmap1
        self.fmap2 = fmap2

        self.att = att
        self.invariant1 = invariant1
        self.invariant2 = invariant2
        self.invariant_weight = invariant_weight
        self.descriptor1 = descriptor1
        self.descriptor2 = descriptor2
        self.transport_gate = transport_gate
        self.candidate_transport = candidate_transport
        self.normalized_weight = normalized_weight
        self.raw_gain_weight = raw_gain_weight
        self.coords = coords_grid(fmap1.shape[0], fmap1.shape[2], fmap1.shape[3], fmap1.device)

    def __call__(self, flow, extra_offset, small_patch=False):

        corr = self.correlation(self.fmap1, self.fmap2, flow, small_patch)
        if self.raw_gain_weight is not None:
            corr = corr + torch.tanh(10.0 * self.raw_gain_weight) * corr
        if self.normalized_weight is not None:
            normalized_corr = self.correlation(
                self.fmap1,
                self.fmap2,
                flow,
                small_patch,
                normalize=True,
            )
            raw_rms = corr.detach().square().mean(dim=1, keepdim=True).sqrt()
            normalized_rms = (
                normalized_corr.detach().square().mean(dim=1, keepdim=True).sqrt()
            )
            normalized_corr = normalized_corr * (
                raw_rms / normalized_rms.clamp_min(1e-6)
            ).clamp(0.1, 10.0)
            corr = corr + torch.tanh(
                10.0 * self.normalized_weight
            ) * normalized_corr
        if self.invariant1 is not None:
            invariant_corr = self.correlation(
                self.invariant1,
                self.invariant2,
                flow,
                small_patch,
            )
            raw_rms = corr.detach().square().mean(dim=1, keepdim=True).sqrt()
            invariant_rms = (
                invariant_corr.detach().square().mean(dim=1, keepdim=True).sqrt()
            )
            invariant_corr = invariant_corr * (
                raw_rms / invariant_rms.clamp_min(1e-6)
            ).clamp(0.1, 10.0)
            if self.candidate_transport is not None:
                discrepancy = self.candidate_discrepancy(
                    self.descriptor1,
                    self.descriptor2,
                    flow,
                    small_patch,
                )
                corr = corr + self.candidate_transport(
                    corr,
                    invariant_corr,
                    discrepancy,
                )
                return corr
            if self.transport_gate is None:
                gate = 1.0
            else:
                correspondence_flow = flow.clone()
                correspondence_flow[:, 1:] = 0
                coords = self.coords - correspondence_flow
                warped_descriptor2 = bilinear_sampler(
                    self.descriptor2,
                    coords.permute(0, 2, 3, 1),
                )
                gate = self.transport_gate(
                    self.descriptor1,
                    warped_descriptor2,
                )
            mix = torch.tanh(10.0 * self.invariant_weight)
            corr = corr + mix * gate * invariant_corr

        return corr

    def candidate_discrepancy(
        self,
        left_descriptor,
        right_descriptor,
        flow,
        small_patch,
    ):
        correspondence_flow = flow.clone()
        correspondence_flow[:, 1:] = 0
        coords = self.coords - correspondence_flow
        warped_right = bilinear_sampler(
            right_descriptor,
            coords.permute(0, 2, 3, 1),
        )
        patch = (3, 3) if small_patch else (1, 9)
        discrepancy = self.get_discrepancy(
            left_descriptor,
            warped_right,
            patch,
        )
        return discrepancy.repeat(1, 4, 1, 1)

    def correlation(
        self,
        left_feature,
        right_feature,
        flow,
        small_patch,
        normalize=False,
    ):
        flow[:, 1:] = 0
        coords = self.coords - flow
        coords = coords.permute(0, 2, 3, 1)
        right_feature = bilinear_sampler(right_feature, coords)
        if normalize:
            scale = left_feature.shape[1] ** 0.5
            left_feature = F.normalize(left_feature, dim=1) * scale
            right_feature = F.normalize(right_feature, dim=1) * scale

        if small_patch:
            psize_list = [(3, 3), (3, 3), (3, 3), (3, 3)]
            dilate_list = [(1, 1), (1, 1), (1, 1), (1, 1)]
        else:
            psize_list = [(1, 9), (1, 9), (1, 9), (1, 9)]
            dilate_list = [(1, 1), (1, 1), (1, 1), (1, 1)]

        N, C, H, W = left_feature.size()
        lefts = torch.split(left_feature, [C // 4] * 4, dim=1)
        rights = torch.split(right_feature, [C // 4] * 4, dim=1)
        corrs = []
        for i in range(len(psize_list)):
            corr = self.get_correlation(lefts[i], rights[i], psize_list[i], dilate_list[i])
            corrs.append(corr)

        final_corr = torch.cat(corrs, dim=1)
        return final_corr

    def get_correlation(self, left_feature, right_feature, psize=(3, 3), dilate=(1, 1)):

        N, C, H, W = left_feature.size()

        di_y, di_x = dilate[0], dilate[1]
        pady, padx = psize[0] // 2 * di_y, psize[1] // 2 * di_x

        left_pad = F.pad(left_feature, [padx, padx, pady, pady], mode='replicate')
        right_pad = F.pad(right_feature, [padx, padx, pady, pady], mode='replicate')

        corr_list = []
        for dy1 in range(0, pady * 2 + 1, di_y):
            for dx1 in range(0, padx * 2 + 1, di_x):
                left_crop = left_pad[:, :, dy1:dy1 + H, dx1:dx1 + W]

                for dy2 in range(0, pady * 2 + 1, di_y):
                    for dx2 in range(0, padx * 2 + 1, di_x):
                        right_crop = right_pad[:, :, dy2:dy2 + H, dx2:dx2 + W]
                        assert right_crop.size() == left_crop.size()
                        corr = (left_crop * right_crop).sum(dim=1, keepdim=True)  # Sum over channels
                        corr_list.append(corr)

        corr_final = torch.cat(corr_list, dim=1)

        return corr_final

    def get_discrepancy(
        self,
        left_descriptor,
        right_descriptor,
        psize=(3, 3),
    ):
        _, channels, height, width = left_descriptor.shape
        pad_y, pad_x = psize[0] // 2, psize[1] // 2
        left_pad = F.pad(
            left_descriptor,
            [pad_x, pad_x, pad_y, pad_y],
            mode="replicate",
        )
        right_pad = F.pad(
            right_descriptor,
            [pad_x, pad_x, pad_y, pad_y],
            mode="replicate",
        )
        discrepancies = []
        for y1 in range(2 * pad_y + 1):
            for x1 in range(2 * pad_x + 1):
                left_crop = left_pad[
                    :, :, y1 : y1 + height, x1 : x1 + width
                ]
                for y2 in range(2 * pad_y + 1):
                    for x2 in range(2 * pad_x + 1):
                        right_crop = right_pad[
                            :, :, y2 : y2 + height, x2 : x2 + width
                        ]
                        discrepancies.append(
                            (left_crop - right_crop)
                            .abs()
                            .mean(dim=1, keepdim=True)
                        )
        return torch.cat(discrepancies, dim=1) / channels**0.5
