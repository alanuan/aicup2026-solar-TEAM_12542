import numpy as np
from common import data,vision
from predict2 import pair_indices,REASONS
from dataset import load_polys
from learning import Classifier
import high_model,detail
import thermal as thermal_model


def flags(polys,objects):
    anomalies=[np.array(s['points'],np.float32) for s in objects if s['label']!='solar_panel']
    if not anomalies or not polys:return np.zeros(len(polys),np.float32)
    return (vision.overlap(anomalies,polys)[1].max(0)>.65).astype(np.float32)


def morphology(maps, signature):
    if not len(maps):
        return np.empty((0, 10), np.float32)
    luminance = maps[..., 2].astype(np.float32)
    robust = detail.relative(signature)[:, 132:264]
    return np.column_stack([
        signature[:, 70], robust[:, 70], signature[:, 126],
        luminance.mean((1, 2)), np.quantile(luminance, .9, axis=(1, 2)),
        robust[:, 110], robust[:, 109], signature[:, 110], signature[:, 13],
        np.minimum(signature[:,3]/np.maximum(.018,signature[:,4]),
                   signature[:,10]/np.maximum(.018,signature[:,11])),
    ]).astype(np.float32)


def heat_shape(maps, signature):
    if not len(maps):
        return np.empty((0, 4))
    luminance = maps[..., 0].astype(np.float32)
    median = np.median(luminance, axis=(1, 2))
    excess = luminance - median[:, None, None]
    peak = excess.max(axis=(1, 2))
    hot_fraction = (excess > np.maximum(.035, .45 * peak)[:, None, None]).mean((1, 2))
    across_rows = np.ptp(luminance.mean(1), axis=1)
    across_columns = np.ptp(luminance.mean(2), axis=1)
    stripe = np.maximum(across_rows, across_columns) / np.maximum(.03, peak)
    return np.column_stack([peak, hot_fraction, stripe, signature[:, 129]])


def raw_predictions(cache, folder, frames, model_dir, seed, split, store):
    nets = {m: Classifier.load(model_dir / f'{m}.npz') for m in data.MODS}
    trees = {m: high_model.load(model_dir / f'{m}_detail.npz') for m in data.MODS}
    heat_model = high_model.load(model_dir / 'thermal.npz', 2)
    outline = {m: high_model.load(model_dir / f'outline_{m}.npz', 1)[0] for m in data.MODS}
    spot = high_model.load(model_dir / 'spots.npz', 1)[0]
    store.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        for mod in data.MODS:
            name = f'{frame}_{mod}.npz'
            with np.load(folder / name) as regions:
                polygons = load_polys(regions)
                maps = regions['maps']
            with np.load(cache / f'detail_{split}' / name) as encoded:
                signature = encoded['det']
            with np.load(cache / f'outline_{split}' / name) as boundary:
                unreliable = outline[mod].predict(boundary['x'])
            experts = {}
            star = np.zeros(len(signature))
            if mod == 'EO':
                star = spot.predict(detail.relative(signature)[:, high_model.spot_columns()])
            else:
                experts['thermal'] = thermal_model.predict(heat_model, maps)
            np.savez(
                store / name, **experts, unreliable=unreliable,
                nn=nets[mod].predict(maps), high=high_model.prob_physical(trees[mod], maps, signature),
                star=star, v1=flags(polygons, seed[f'{mod}/{frame}']), shape=heat_shape(maps, signature),
                morph=morphology(maps, signature),
            )


THRESHOLDS = {'EO': .61, 'IR': .69}
OUTLINE_LIMIT = {'EO': .68, 'IR': .76}


def visible_evidence(entry, neural, detail_score, conditional):
    star, flag = entry['star'], entry['v1']
    mask = entry['shape'][:, 3]
    texture, relative_texture, level, row_mean, row_tail = entry['morph'][:, :5].T
    multiple_marks = entry['morph'][:, 9]
    rarity = np.clip((star - np.median(star)) / .55, 0, 1) if len(star) else star
    spot = (.70 * star + .18 * rarity + .12 * neural) * (.72 + .36 * multiple_marks)
    score = np.maximum(.67 * detail_score + .19 * neural + .14 * flag, spot)
    score = np.maximum(score, flag * (.42 + .14 * neural + .28 * detail_score))
    # Impact marks disrupt cell texture and introduce a consistent cross-row contrast.
    impact = (np.clip(row_mean / .023, 0, 1) * np.clip(row_tail / .15, 0, 1)
              * np.clip((relative_texture - .3) / 1.5, 0, 1) * np.clip((.025 - mask) / .022, 0, 1))
    score = np.maximum(score, .78 * impact + .12 * neural + .10 * detail_score)
    fracture = (np.clip((texture - 3.7) / 2, 0, 1) * np.clip((relative_texture + .2) / 1.35, 0, 1)
                * np.clip((.6 - level) / .20, 0, 1))
    label = conditional.argmax(1) + 1
    label = np.where((spot > .44) & (star > detail_score + .04), 1, label)
    label = np.where((impact > .68) & (spot < .64), 2, label)
    return score, label, fracture


def infrared_evidence(entry, neural, detail_score, conditional):
    responses = entry['nn'][:, 1:]
    flag = entry['v1']
    if len(responses):
        median = np.median(responses, axis=0)
        mad = np.median(abs(responses - median), axis=0)
        relative = (responses - median) / np.maximum(1.4826 * mad, .065)
        distinctive = np.clip((relative.max(1) - 2.) / 6., 0, 1)
    else:
        distinctive = neural
    score = np.maximum(.53 * neural + .34 * detail_score + .13 * flag,
                       .77 * neural + .20 * distinctive + .03 * flag)
    hot_fraction, stripe_contrast = entry['shape'][:, 1:3].T
    stripe = ((stripe_contrast > .67) & (hot_fraction > .12)
              & (hot_fraction < .49) & (conditional[:, 1] > .36))
    label = np.where(stripe, 2, conditional.argmax(1) + 1)
    label = np.where((hot_fraction < .12) & (conditional[:, 0] > .26), 1, label)
    broad = np.clip((hot_fraction - .065) * 4.7, 0, 1)
    broad_heat = (np.clip((conditional[:, 2] - .28) / .42, 0, 1) * broad
                  * np.clip((entry['morph'][:, 6] - .65) / 1.8, 0, 1))
    score = np.maximum(score, .72 * broad_heat + .22 * neural + .06 * detail_score)
    distributed = np.maximum(conditional[:, 2], broad * (1 - conditional[:, 1]) * (1 - conditional[:, 0] * .63))
    return score, label, distributed


def combine(polys, fields):
    v, kind = [], []
    for mod, entry in zip(data.MODS, fields):
        nn, high = entry['nn'], entry['high']
        neural = 1 - nn[:, 0]
        detail_score = .29 * high[:, 0] + .46 * high[:, 1] + .25 * high[:, 2]
        conditional = nn[:, 1:] / np.maximum(1e-6, neural[:, None])
        if mod == 'EO':
            score, label, optical_fracture = visible_evidence(entry, neural, detail_score, conditional)
        else:
            score, label, thermal = infrared_evidence(entry, neural, detail_score, conditional)
        mask = entry['shape'][:, 3]
        score *= np.clip(1. - 2.5 * np.maximum(0, mask - .025), .25, 1)
        v.append(score)
        kind.append(label)
    bindings=pair_indices(*polys)
    deep_support=0.
    for i,j,q in bindings:
        # Transfer confidence only after scene-wise registration and evidence of
        # distributed heating; registration does not transfer polygon coordinates.
        ir_strength=v[1][j]
        link=q*ir_strength*(.20+.80*thermal[j])
        if q>.66 and thermal[j]>.57 and ir_strength>.53:
            deep_support=max(deep_support,float(link))
        if link>.38:
            v[0][i]=max(v[0][i],1.30*link+.15*v[0][i])
            if v[0][i]>.43:
                kind[0][i]=3; kind[1][j]=3
        elif v[0][i]>.55 and ir_strength>.40 and q>.8 and kind[1][j]!=2:
            kind[1][j]=4 if fields[1]['shape'][j,1]<.13 else 3
        # Reciprocal thermal detection requires a visible anomaly, an aligned module
        # and a thermal irregularity already identified within the infrared crop.
        if v[0][i]>.48 and thermal[j]>.53 and q>.50 and ir_strength>.37:
            support=q*np.clip((v[0][i]-.29)/.39,0,1)*thermal[j]
            v[1][j]=max(ir_strength,.65*ir_strength+.42*support+.18*thermal[j])
            if support>.42:
                kind[1][j]=3
    if len(v[0]):
        corroboration=np.maximum(fields[0]['v1']*.62,np.clip((deep_support-.22)/.38,0,1))
        optical=.17+.58*optical_fracture+.18*corroboration
        supported=(corroboration>.3)&(fields[0]['shape'][:,3]<.012)&(optical>v[0])
        v[0]=np.where(supported,optical,v[0])
        kind[0]=np.where(supported,3,kind[0])
    if len(v[1]):
        # Use thermal contrast against neighbouring modules to corroborate a compact
        # hotspot where a classifier trained on another flight has low confidence.
        channels=fields[1]['morph']
        compact=fields[1]['nn'][:,1]
        heat_outlier=np.clip((channels[:,5]-.5)/6,0,1)
        cell_response=np.clip((channels[:,7]-.05)/.10,0,1)
        extra=.49*compact+.31*heat_outlier+.16*cell_response+.08*fields[1]['v1']
        v[1]=np.maximum(v[1],extra*np.clip(1.-4*fields[1]['shape'][:,3],.2,1))
        # A concentrated high-contrast cell can be hotter than its surrounding
        # damaged module. Detect the single-cell component in the rectified IR view.
        m=fields[1]['morph']
        cell=(kind[1]==3)&(m[:,5]>6.)&(m[:,4]>.135)&(m[:,1]<1.65)
        kind[1]=np.where(cell,4,kind[1])
        # Distinguish a rectilinear bypass-diode band from a smooth reflection.
        # Diffuse mosaic and compact-cell faults have different shapes.
        physical=fields[1]['thermal']
        band=.50*v[1]+.50*physical
        mosaic=v[1]+np.clip((physical-.13)*.70,-.09,.05)
        v[1]=np.where(kind[1]==2,band,np.where(kind[1]==3,mosaic,v[1]))
    return v,kind


def get_scene(folder, raw, frame):
    polys, fields = [], []
    for mod in data.MODS:
        name = f'{frame}_{mod}.npz'
        with np.load(folder / name) as region:
            polys.append(load_polys(region))
        with np.load(raw / name) as votes:
            fields.append(dict(votes))
    return polys, fields


def answers(folder, raw, frames, reasons=REASONS):
    predictions = {}
    for frame in frames:
        polygons, fields = get_scene(folder, raw, frame)
        scores, kinds = combine(polygons, fields)
        for mod, regions, votes, labels, field in zip(data.MODS, polygons, scores, kinds, fields):
            objects = []
            for polygon, vote, kind, error in zip(regions, votes, labels, field['unreliable']):
                anomalous = vote >= THRESHOLDS[mod]
                if error > OUTLINE_LIMIT[mod] and (not anomalous or error > .91):
                    continue
                obj = {'label': 'solar_panel', 'points': [[round(float(x), 2), round(float(y), 2)] for x, y in polygon]}
                if anomalous:
                    obj.update(label=data.ANOMALY[mod], reason=reasons[mod][kind - 1])
                objects.append(obj)
            predictions[f'{mod}/{frame}'] = objects
    return predictions
