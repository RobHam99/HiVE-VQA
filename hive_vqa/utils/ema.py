import copy

import torch


class EMA:
    """Exponential moving average of a model, tracked via its state_dict so that
    both parameters and floating-point buffers are blended.

    The shadow model is maintained on rank 0 only (``update`` is called from the
    main process) and broadcast to the other ranks when it needs to be evaluated.
    """

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()

        with torch.no_grad():
            for p_ema, p_model in zip(self.ema_model.parameters(), model.parameters()):
                p_ema.copy_(p_model.data.clone().detach())
                p_ema.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        ema_state = self.ema_model.state_dict()
        model_state = model.state_dict()
        for k in ema_state.keys():
            if ema_state[k].dtype.is_floating_point:
                updated_weight = (ema_state[k] * self.decay) + (model_state[k] * (1 - self.decay))
                ema_state[k].copy_(updated_weight)
