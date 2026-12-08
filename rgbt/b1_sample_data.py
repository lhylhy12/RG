"""Original B1 operations and BGR geometry, with explicit damage direction."""
import numpy as np

from .b1_official import OfficialStrongTrainDataset, augmentation_event
from .b1_objective import (CLEAN, RGB_MISSING, THERMAL_MISSING,
                           RGB_DEGRADED, THERMAL_DEGRADED)
from .common import digest
from .robustness import sample_seed


def event_state(kind, target):
    if kind == 'clean':
        return CLEAN
    if kind == 'dropout':
        return RGB_MISSING if target == 'rgb' else THERMAL_MISSING
    if kind not in ('global', 'local') or target not in ('rgb', 'thermal'):
        raise ValueError('Invalid B1 event')
    return RGB_DEGRADED if target == 'rgb' else THERMAL_DEGRADED


def set_b1_epoch(dataset, sampler, epoch):
    dataset.set_epoch(epoch)
    sampler.set_epoch(epoch)
    # Keep worker tags on the actual epoch; only the permutation uses epoch+1.
    sampler.sampler.set_epoch(epoch + 1)


class SampleB1Dataset(OfficialStrongTrainDataset):
    def __getitem__(self, index):
        arrays = super().__getitem__(index)
        position = index[1] if isinstance(index, tuple) else index
        item = self.names[int(self.order[position])]
        kind, target = augmentation_event(self.recipe, seed=self.config['seed'],
                                          epoch=self.epoch, sample_id=item)
        return (*arrays, np.int64(event_state(kind, target)))

    def input_plan(self, sampler_epoch):
        # Include the DDP permutation and geometry seed, not just event marginals.
        entries = []
        counts = [0] * 5
        for index, value in enumerate(self.order):
            item = self.names[int(value)]
            kind, target = augmentation_event(self.recipe, seed=self.config['seed'],
                                              epoch=self.epoch, sample_id=item)
            state = event_state(kind, target)
            counts[state] += 1
            geometry_seed = sample_seed(self.protocol, self.meta['dataset'], item,
                                       f"official/{self.config['seed']}/{self.epoch}/{index}", 0)
            entries.append((item, geometry_seed, state))
        return {'counts': counts, 'sha256': digest({'positions': entries,
                'sampler_epoch': sampler_epoch, 'sampler_seed': 0,
                'recipe': self.recipe, 'scales': self.config['train_scales'],
                'crop': self.config['crop_size'], 'protocol': self.protocol})}
