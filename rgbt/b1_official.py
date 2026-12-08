"""Original B1 corruption recipe on the new CMX base's unchanged geometry."""
from functools import partial

import numpy as np

from .augment import augment_pair, augmentation_probabilities, paired_seed
from .cmx_official import load_official_pair, train_preprocess
from .common import digest
from .data import TrainDataset
from .robustness import sample_seed


PARAMETERS = ('rgb_gamma', 'rgb_gain', 'rgb_noise_sigma', 'thermal_noise_sigma',
              'blur_kernels', 'cutout_area_fraction', 'glare_radius_fraction', 'glare_strength')


def validate_strong_recipe(recipe):
    probabilities = augmentation_probabilities(recipe)
    missing = set(PARAMETERS) - set(recipe)
    if missing:
        raise ValueError('B1 recipe missing parameters: ' + ', '.join(sorted(missing)))
    return probabilities


def augmentation_event(recipe, *, seed, epoch, sample_id):
    """Cheap audit of the original B1 event draws, without loading an image."""
    rng = np.random.default_rng(paired_seed(seed, epoch, sample_id, 'strong'))
    if rng.random() >= recipe['clean_probability']:
        target = 'rgb' if rng.integers(0, 2) == 0 else 'thermal'
        kinds = ['dropout', 'global', 'local']
        kind = str(rng.choice(kinds, p=[recipe['kind_probabilities'][k] for k in kinds]))
        if kind in recipe.get('enabled_kinds', kinds):
            return kind, target
    return 'clean', None


def transform_crop(rgb, thermal, normalized_rgb, normalized_thermal, *, protocol,
                   recipe, seed, epoch, sample_id):
    """Reuse B1 pixel operations; preserve the base's clean and healthy arrays."""
    a, b, info = augment_pair(rgb, thermal, protocol, recipe,
                             seed=seed, epoch=epoch, sample_id=sample_id)
    if info['damaged_modality'] == 'rgb':
        normalized_rgb = a.transpose(1, 2, 0)
    elif info['damaged_modality'] == 'thermal':
        normalized_thermal = b.transpose(1, 2, 0)
    return normalized_rgb, normalized_thermal


class OfficialStrongTrainDataset(TrainDataset):
    """Base BGR/OpenCV sampling and geometry, then B1 on the unpadded crop."""
    def __init__(self, root, config, protocol):
        self.recipe = config['strong_augment']
        validate_strong_recipe(self.recipe)
        if config.get('selection') != 'official_periodic' or 'missing_augment' in config:
            raise ValueError('B1 on the new base requires official_periodic and no missing_augment')
        super().__init__(root, config, protocol)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            epoch, index = index
            if self.epoch != epoch:
                self.set_epoch(epoch)
        item = self.names[int(self.order[index])]
        rgb, thermal, gt = load_official_pair(self.root, item)
        seed = sample_seed(self.protocol, self.meta['dataset'], item,
                           f"official/{self.config['seed']}/{self.epoch}/{index}", 0)
        transform = partial(transform_crop, protocol=self.protocol, recipe=self.recipe,
                            seed=self.config['seed'], epoch=self.epoch, sample_id=item)
        return train_preprocess(rgb, thermal, gt, self.config, self.protocol, seed,
                                crop_transform=transform)

    def augmentation_plan(self):
        entries = []
        counts = dict.fromkeys(['clean', 'rgb_only', 'thermal_only', 'global', 'local'], 0)
        for index in self.order:
            item = self.names[int(index)]
            kind, target = augmentation_event(self.recipe, seed=self.config['seed'],
                                              epoch=self.epoch, sample_id=item)
            condition = ('thermal_only' if target == 'rgb' else 'rgb_only') if kind == 'dropout' else kind
            counts[condition] += 1
            entries.append((item, kind, target))
        return {'counts': counts, 'sha256': digest({'seed': self.config['seed'],
                'epoch': self.epoch, 'recipe': self.recipe, 'positions': entries})}


class RGFStrongTrainDataset(OfficialStrongTrainDataset):
    """Keep original B1 tensors; attach explicit R/T availability for task losses."""
    def __getitem__(self, index):
        arrays = super().__getitem__(index)
        position = index[1] if isinstance(index, tuple) else index
        item = self.names[int(self.order[position])]
        kind, target = augmentation_event(self.recipe, seed=self.config['seed'],
                                          epoch=self.epoch, sample_id=item)
        present = np.array([not (kind == 'dropout' and target == 'rgb'),
                            not (kind == 'dropout' and target == 'thermal')], dtype=np.bool_)
        return (*arrays, present)
