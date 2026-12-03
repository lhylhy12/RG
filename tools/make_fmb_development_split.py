"""Freeze a train-only FMB development split; never open official test pixels.

Numeric runs are conservative protection groups, NOT verified scene identities.
Only NumPy/Pillow (already in the project environment) are required.
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbt.common import canonical, digest, manifest, sha256


THRESHOLDS = dict(phash_hamming_max=10, ncc_min=0.90, tiled_ssim_min=0.88,
                  min_gray_std=2.0, review_phash_hamming_max=24)


def numeric_runs(names):
    groups = []
    for name in sorted(names, key=int):
        if not groups or int(name) != int(groups[-1][-1]) + 1:
            groups.append([])
        groups[-1].append(name)
    return groups


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        a, b = sorted((self.find(i), self.find(j)))
        self.parent[b] = a


def descriptor(image):
    gray = image.convert('L')
    thumb = np.asarray(gray.resize((64, 48), Image.Resampling.LANCZOS), dtype=np.float64)
    small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    dct = np.cos(np.pi * (np.arange(32)[None, :] + 0.5) * np.arange(8)[:, None] / 32)
    low = (dct @ small @ dct.T).ravel()[1:]  # exclude DC, 63 bits
    bits = np.packbits(low > np.median(low))
    vector = thumb.ravel() - thumb.mean()
    norm = np.linalg.norm(vector)
    unit = vector / max(norm, 1e-12)
    # Local SSIM uses 8x8 tiles; identical layout in both modalities.
    tiles = thumb.reshape(6, 8, 8, 8).transpose(0, 2, 1, 3).reshape(48, 64)
    return dict(phash=bits, unit=unit, std=float(thumb.std()), tiles=tiles,
                mean=float(thumb.mean()), tile_mean=tiles.mean(1), tile_var=tiles.var(1))


def similarity(a, b):
    ncc = float(a['unit'] @ b['unit'])
    ma, mb = a['tile_mean'], b['tile_mean']
    covariance = ((a['tiles'] - ma[:, None]) * (b['tiles'] - mb[:, None])).mean(1)
    c1, c2 = (0.01 * 255)**2, (0.03 * 255)**2
    ssim = ((2*ma*mb+c1) * (2*covariance+c2) /
            ((ma*ma+mb*mb+c1) * (a['tile_var']+b['tile_var']+c2))).mean()
    return ncc, float(ssim)


def collect(root, meta, names):
    allowed = set(names)
    features, histograms, brightness, hashes = [], [], [], []
    opened = set()
    for i, name in enumerate(names):
        assert name in allowed and meta['samples'][name]['split'] == 'train'
        pair, hashed = [], {}
        for folder in ('RGB', 'Thermal', 'Label'):
            # Every pixel read is guarded by the official train whitelist.
            assert name in allowed
            path = root / folder / (name + '.png')
            raw = path.read_bytes()
            checksum = hashlib.sha256(raw).hexdigest()
            if checksum != meta['samples'][name]['sha256'][folder]:
                raise ValueError(f'Train file SHA256 mismatch: {folder}/{name}.png')
            hashed[folder] = checksum
            with Image.open(io.BytesIO(raw)) as im:
                if im.size != (meta['samples'][name]['width'], meta['samples'][name]['height']):
                    raise ValueError(f'Unexpected image size: {folder}/{name}')
                if folder == 'Label':
                    label = np.asarray(im)
                    if label.ndim != 2 or not np.isin(label, np.arange(15)).all():
                        raise ValueError(f'Unexpected training label IDs: {name}')
                    histograms.append(np.bincount(label.ravel(), minlength=15))
                else:
                    pair.append(descriptor(im))
            opened.add((folder, name))
        features.append(pair)
        brightness.append(pair[0]['mean'])
        hashes.append(hashed)
        if (i+1) % 100 == 0 or i+1 == len(names):
            print(f'[train only] {i+1}/{len(names)}', flush=True)
    assert opened == {(folder, name) for folder in ('RGB','Thermal','Label') for name in names}
    return features, np.asarray(histograms), np.asarray(brightness), hashes, len(opened)


def find_edges(features, hashes, run_of):
    lut = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)
    packed = np.array([[d['phash'] for d in pair] for pair in features])
    edges, review_by_runs = [], {}
    for i in range(len(features)-1):
        later = np.arange(i+1, len(features))
        hamming = lut[np.bitwise_xor(packed[i], packed[i+1:])].sum(2)
        same_pair = np.array([hashes[i]['RGB'] == hashes[j]['RGB'] and
                              hashes[i]['Thermal'] == hashes[j]['Thermal'] for j in later])
        keep = ((hamming.max(1) <= THRESHOLDS['review_phash_hamming_max']) | same_pair)
        keep &= run_of[later] != run_of[i]
        for offset in np.flatnonzero(keep):
            j = int(later[offset])
            values = [similarity(features[i][m], features[j][m]) for m in (0,1)]
            stable = all(features[k][m]['std'] >= THRESHOLDS['min_gray_std']
                         for k in (i,j) for m in (0,1))
            exact = bool(same_pair[offset])
            near = (stable and int(hamming[offset].max()) <= THRESHOLDS['phash_hamming_max']
                    and min(v[0] for v in values) >= THRESHOLDS['ncc_min']
                    and min(v[1] for v in values) >= THRESHOLDS['tiled_ssim_min'])
            row = dict(i=i, j=j, run_a=int(run_of[i])+1, run_b=int(run_of[j])+1,
                       phash_hamming=[int(v) for v in hamming[offset]],
                       ncc=[round(v[0], 8) for v in values],
                       tiled_ssim=[round(v[1], 8) for v in values],
                       exact_pair=exact, near_duplicate=bool(near))
            if exact or near:
                edges.append(row)
            key = tuple(sorted((row['run_a'], row['run_b'])))
            rank = (min(row['tiled_ssim']), min(row['ncc']), -max(row['phash_hamming']))
            previous = review_by_runs.get(key)
            if previous is None or rank > previous[0]:
                review_by_runs[key] = (rank, row)
    return edges, [v[1] for v in sorted(review_by_runs.values(), key=lambda x:x[0], reverse=True)]


def choose_val(groups, hist, bins):
    total_n = len(hist)
    pixels = hist.sum(0).astype(np.float64)
    images = (hist > 0).sum(0).astype(np.float64)
    brightness_total = np.bincount(bins, minlength=4).astype(np.float64)
    rows = []
    for group in groups:
        idx = np.asarray(group['indices'])
        rows.append((len(idx), hist[idx].sum(0).astype(np.float64),
                     (hist[idx] > 0).sum(0).astype(np.float64),
                     np.bincount(bins[idx], minlength=4).astype(np.float64)))
    low, high = int(np.ceil(total_n*.18)), int(np.floor(total_n*.22))
    best = None
    valid = 0
    # <=20 groups: exhaustive search with pruning; no model/test metric is used.
    def visit(k, selected, n, px, present, light):
        nonlocal best, valid
        if n > high:
            return
        if k == len(rows):
            if n < low or len(selected) < 3 or len(rows)-len(selected) < 3:
                return
            if not ((present[1:] > 0).all() and (present[1:] < images[1:]).all()):
                return
            fraction = n / total_n
            size = abs(fraction - .20)
            image_error = np.abs(present[1:]/images[1:] - fraction).mean()
            pixel_error = np.abs(px[1:]/pixels[1:] - fraction).mean()
            light_error = np.abs(light/brightness_total - fraction).mean()
            score = float(2*size + image_error + .5*pixel_error + .5*light_error)
            valid += 1
            # Seed42 only resolves exact score ties; selection otherwise exhaustive.
            tie = digest(dict(seed=42, selected=selected))
            candidate = (round(score, 14), tie)
            if best is None or candidate < best[0]:
                best = (candidate, selected[:], dict(score=score, size_error=float(size),
                        class_image_error=float(image_error), class_pixel_error=float(pixel_error),
                        brightness_error=float(light_error)))
            return
        visit(k+1, selected, n, px, present, light)
        count, gp, gi, gb = rows[k]
        visit(k+1, selected+[k], n+count, px+gp, present+gi, light+gb)
    visit(0, [], 0, np.zeros(15), np.zeros(15), np.zeros(4))
    if best is None:
        raise ValueError('No feasible grouped 18%-22% split with all foreground classes. Do not split groups silently.')
    return set(best[1]), dict(best[2], feasible_candidates=valid, val_size_bounds=[low,high])


def statistics(indices, hist, bins, classes):
    idx = np.asarray(indices)
    h = hist[idx]
    return dict(count=len(idx), brightness_quartiles=np.bincount(bins[idx], minlength=4).tolist(),
                classes=[dict(id=c, name=name, images=int((h[:,c]>0).sum()),
                              pixels=int(h[:,c].sum())) for c,name in enumerate(classes)])


def freeze(path, raw):
    path = Path(path)
    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError(f'Refusing to overwrite a different frozen artifact: {path}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def review_sheet(path, rows, names, root):
    # This artifact contains TRAIN RGB/thermal thumbnails only; never opens test.
    allowed = set(names)
    rows = rows[:24]
    canvas = Image.new('RGB', (1000, max(1,len(rows))*115), 'white')
    draw = ImageDraw.Draw(canvas)
    for k,row in enumerate(rows):
        a, b = names[row['i']], names[row['j']]
        assert a in allowed and b in allowed
        text = (f'run {row["run_a"]} {a} / run {row["run_b"]} {b} | '
                f'phash={row["phash_hamming"]} NCC={row["ncc"]} SSIM={row["tiled_ssim"]}')
        draw.text((4,k*115+2), text, fill='black')
        for col,(folder,name) in enumerate((('RGB',a),('RGB',b),('Thermal',a),('Thermal',b))):
            with Image.open(root/folder/(name+'.png')) as im:
                canvas.paste(im.convert('RGB').resize((120,90)), (col*245+5,k*115+23))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--review', type=Path, help='Optional train-only cross-split similarity contact sheet')
    parser.add_argument('--merge-related', nargs='*', default=[], metavar='IMAGE_A:IMAGE_B',
                        help='Train-only image pairs whose numeric runs must merge after visual review')
    args = parser.parse_args()
    for output in (args.output, args.output.with_suffix('.sha256'), args.review):
        if output and output.resolve().is_relative_to(args.data.resolve()):
            raise ValueError('All outputs must be outside the original dataset directory')
    before = sha256(args.data/'manifest.json')
    meta = manifest(args.data)
    if meta['dataset'].lower() != 'fmb' or len(meta['splits']['train']) != 1220:
        raise ValueError('Expected the prepared official FMB train1220 manifest')
    names = sorted(meta['splits']['train'], key=int)
    if len(set(names)) != 1220:
        raise ValueError('Duplicate training IDs')
    # Test names are used ONLY as metadata for the disjointness assertion.
    assert set(names).isdisjoint(meta['splits']['test'])
    runs = numeric_runs(names)
    lookup = {name:i for i,name in enumerate(names)}
    run_of = np.empty(len(names), dtype=int)
    for k,run in enumerate(runs):
        for name in run:
            run_of[lookup[name]] = k
    features, hist, light, hashes, opened = collect(args.data, meta, names)
    train_hist = np.asarray(meta['stats']['train']['label_histogram'])
    if train_hist.shape != (15,) or not np.array_equal(hist.sum(0), train_hist):
        raise ValueError('Training label histogram disagrees with source manifest')
    thresholds = np.quantile(light, [.25,.5,.75])
    bins = np.searchsorted(thresholds, light, side='right')
    edges, nearest = find_edges(features, hashes, run_of)
    uf = UnionFind(len(runs))
    for edge in edges:
        uf.join(edge['run_a']-1, edge['run_b']-1)
    manual, manual_evidence = [], []
    for pair in args.merge_related:
        image_a,image_b = pair.split(':')
        if image_a not in lookup or image_b not in lookup:
            raise ValueError('Manual review witnesses must both belong to official train')
        i,j = lookup[image_a],lookup[image_b]
        a,b = int(run_of[i])+1,int(run_of[j])+1
        if a == b:
            raise ValueError('Manual witness images already belong to the same numeric run')
        manual.append(sorted((a,b)))
        values = [similarity(features[i][m],features[j][m]) for m in (0,1)]
        manual_evidence.append(dict(a=image_a,b=image_b,run_a=a,run_b=b,
            ncc=[round(v[0],8) for v in values],
            tiled_ssim=[round(v[1],8) for v in values],
            reason='Visual review: shared stable landmarks or near-frame appearance; conservative merge, not an official route identity'))
        uf.join(a-1,b-1)
    components = {}
    for i in range(len(names)):
        key = uf.find(int(run_of[i]))
        components.setdefault(key, []).append(i)
    groups = [dict(group_id=f'G{k+1:02d}', indices=indices,
                   runs=sorted({int(run_of[i])+1 for i in indices}))
              for k,indices in enumerate(components.values())]
    selected, objective = choose_val(groups, hist, bins)
    val_idx = sorted(i for k in selected for i in groups[k]['indices'])
    train_idx = sorted(set(range(len(names)))-set(val_idx))
    val_set = set(val_idx)
    cross_rows = [row for row in nearest if (row['i'] in val_set) != (row['j'] in val_set)]
    assert all((e['i'] in val_set) == (e['j'] in val_set) for e in edges)
    assert all(len({i in val_set for i in group['indices']}) == 1 for group in groups)
    assert set(train_idx).isdisjoint(val_set) and len(train_idx)+len(val_idx)==1220
    assert sha256(args.data/'manifest.json') == before
    def public_row(row):
        return {**{key:value for key,value in row.items() if key not in ('i','j')},
                'a':names[row['i']], 'b':names[row['j']]}
    payload = dict(
        protocol='fmb_train_only_grouped_development_v1', seed=42,
        source=dict(dataset='FMB', official_train_count=1220,
                    manifest_sha256=meta['manifest_sha256'], manifest_file_sha256=before,
                    official_train_ids_sha256=digest(names),
                    script_sha256=sha256(__file__)),
        policy=dict(target_val_fraction=.20, selection_scope='official train only',
                    numeric_runs_are_indivisible=True, physical_scene_independence_verified=False,
                    similarity=THRESHOLDS, manual_merge_runs=sorted(manual),
                    objective='2*abs(val_fraction-.20) + mean_abs_class_image_share_error + 0.5*mean_abs_class_pixel_share_error + 0.5*mean_abs_brightness_bin_share_error; errors relative to actual val_fraction; foreground classes only',
                    constraints='val18%-22%; >=3 groups per side; every foreground class present on both sides',
                    limitations=['Filename gaps are not official scene/route labels.',
                                 'Perceptual similarity can miss different views of the same physical location.',
                                 'Brightness quartiles are a proxy, not weather or day/night annotations.',
                                 'Do not select this split using model or official test scores.']),
        splits=dict(train_sub=[names[i] for i in train_idx], val_sub=[names[i] for i in val_idx]),
        numeric_runs=[dict(run_id=k+1, count=len(run), start=run[0], end=run[-1]) for k,run in enumerate(runs)],
        groups=[dict(group_id=g['group_id'], runs=g['runs'], count=len(g['indices']),
                     subset='val_sub' if k in selected else 'train_sub',
                     ids=[names[i] for i in g['indices']]) for k,g in enumerate(groups)],
        similarity_merge_edges=[public_row(row) for row in edges],
        visual_review_merge_evidence=sorted(manual_evidence,key=lambda r:(r['a'],r['b'])),
        nearest_cross_split_pairs_for_review=[public_row(row) for row in cross_rows[:24]],
        brightness_quantile_thresholds=thresholds.tolist(),
        statistics=dict(official_train=statistics(list(range(len(names))), hist,bins,meta['class_names']),
                        train_sub=statistics(train_idx,hist,bins,meta['class_names']),
                        val_sub=statistics(val_idx,hist,bins,meta['class_names'])),
        optimization=objective,
        checks=dict(train_files_verified_sha256=opened, official_test_pixel_files_opened=0,
                    official_test_ids_disjoint=True, original_manifest_unchanged=True,
                    partition_complete_disjoint=True, numeric_run_splits=0,
                    detected_near_duplicate_edges_crossing=0, all_foreground_classes_both_sides=True),
        training_integration='Standalone split specification. Existing trainer still uses all official train1220; no automatic subset activation. Final baseline/method comparison must retrain all1220 using fixed development settings.')
    payload['payload_sha256'] = digest(payload)
    raw = (json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
    file_hash = hashlib.sha256(raw).hexdigest()
    checksum_path = args.output.with_suffix('.sha256')
    checksum = (file_hash+'  '+args.output.name+'\n').encode('ascii')
    # Check both destinations before writing either.
    for path,content in ((args.output,raw),(checksum_path,checksum)):
        if path.exists() and path.read_bytes()!=content:
            raise FileExistsError(f'Refusing to overwrite different frozen artifact: {path}')
    freeze(args.output,raw)
    freeze(checksum_path,checksum)
    if args.review:
        review_sheet(args.review,cross_rows,names,args.data)
    print(f'COMPLETE: train_sub={len(train_idx)} val_sub={len(val_idx)}; numeric_runs={len(runs)} groups={len(groups)}; cross_run_edges={len(edges)}')
    print(f'val runs: {[runs_id for k in sorted(selected) for runs_id in groups[k]["runs"]]}')
    print(f'JSON SHA256: {file_hash}')


if __name__ == '__main__':
    main()
