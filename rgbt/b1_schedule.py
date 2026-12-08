"""Explicit, continuous LR retargeting for the paired 500 -> 300 budget change."""


def learning_rate(cfg, current, steps):
    total = cfg['epochs'] * steps
    warmup = cfg['warmup_epochs'] * steps
    if not 0 <= current <= total:
        raise ValueError('Update outside configured training budget')
    change = cfg.get('lr_retarget')
    if change:
        original, switch = change['original_epochs'], change['switch_epoch']
        if not cfg['warmup_epochs'] <= switch < cfg['epochs'] < original:
            raise ValueError('Expected warmup <= switch < final < original epochs')
    if current < warmup:
        return cfg['lr'] * (current / max(1, warmup))
    if not change:
        return cfg['lr'] * (1 - current / total) ** cfg['lr_power']
    boundary = switch * steps
    if current < boundary:
        return cfg['lr'] * (1 - current / (original * steps)) ** cfg['lr_power']
    anchor = cfg['lr'] * (1 - switch / original) ** cfg['lr_power']
    return anchor * ((total - current) / (total - boundary)) ** cfg['lr_power']
