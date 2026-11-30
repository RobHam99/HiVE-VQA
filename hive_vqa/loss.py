import torch
import torch.nn as nn


# plcc_loss is from FAST-VQA (https://github.com/VQAssessment/FAST-VQA-and-FasterVQA),
# licensed under the S-Lab License 1.0 (non-commercial use only). See NOTICE.md.
def plcc_loss(y_pred, y):
    sigma_hat, m_hat = torch.std_mean(y_pred, unbiased=False)
    y_pred = (y_pred - m_hat) / (sigma_hat + 1e-8)
    sigma, m = torch.std_mean(y, unbiased=False)
    y = (y - m) / (sigma + 1e-8)
    loss0 = torch.nn.functional.mse_loss(y_pred, y) / 4
    rho = torch.mean(y_pred * y)
    loss1 = torch.nn.functional.mse_loss(rho * y_pred, y) / 4
    return ((loss0 + loss1) / 2).float()


def rescaled_l2_loss(y_pred, y, eps=1e-8):
    y_pred_rs = (y_pred - y_pred.mean()) / (y_pred.std() + eps)
    y_rs = (y - y.mean()) / (y.std() + eps)
    return torch.nn.functional.mse_loss(y_pred_rs, y_rs)


class VQALoss(nn.Module):
    """Weighted combination of PLCC and ranking loss.

    Args:
        plcc_weight (float): Weight for PLCC term.
        rank_weight (float): Weight for ranking loss term.
        l2_weight (float): Weight for plain MSE term between predictions and targets.
        normalize_rank (bool): If True, normalize ranking loss by batch size.
    """

    def __init__(
        self,
        plcc_weight: float = 1.0,
        rank_weight: float = 0.0,
        l2_weight: float = 0.0,
        normalize_rank: bool = True,
        rank_margin: float = 1.0,
    ):
        super().__init__()
        self.plcc_weight = float(plcc_weight)
        self.rank_weight = float(rank_weight)
        self.l2_weight = float(l2_weight)
        self.normalize_rank = normalize_rank
        self.rank_criterion = nn.MarginRankingLoss(margin=rank_margin)

    def create_rank_pairs(self, y_pred, y_true):
        pred_diff = y_pred.unsqueeze(1) - y_pred.unsqueeze(0)  # shape [batch_size, batch_size]
        true_diff = y_true.unsqueeze(1) - y_true.unsqueeze(0)  # shape [batch_size, batch_size]
        target = torch.sign(true_diff).view(-1)  # shape [batch_size*batch_size]
        mask = target != 0   # Only consider pairs with different true values

        pred_diff = pred_diff.view(-1)[mask]
        target = target[mask]
        return pred_diff, torch.zeros_like(pred_diff), target

    def forward(self, y_pred, y_true):
        y_pred = y_pred.float().view(-1)
        y_true = y_true.float().view(-1)

        zero = torch.zeros((), device=y_pred.device, dtype=y_pred.dtype)

        plcc = plcc_loss(y_pred, y_true) if self.plcc_weight != 0.0 else zero

        if self.rank_weight != 0.0:
            x1, x2, target = self.create_rank_pairs(y_pred, y_true)
            rank = self.rank_criterion(x1, x2, target)
        else:
            rank = zero

        l2 = (
            torch.nn.functional.mse_loss(y_pred, y_true)
            if self.l2_weight != 0.0
            else zero
        )

        total_loss = (
            self.plcc_weight * plcc +
            self.rank_weight * rank +
            self.l2_weight * l2
        )

        return total_loss