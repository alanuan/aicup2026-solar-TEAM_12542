"""CPU panel scoring, defect classification and image-conditioned reason retrieval."""
import numpy as np
import vision

from data import ANOMALY
from vision import overlap, nms

# Balance the two training classes separately for each tree. Thresholds apply
# to these ensemble votes, which are not calibrated defect probabilities.
PANEL_THRESHOLD = .47
DEFECT_THRESHOLD = {"EO": .34, "IR": .33}
RELATIVE = np.r_[0:37, 37, 40, 45, 52, 53, 60, 67, 68, 85:105]


class Forest:
    def __init__(self, trees):
        self.trees = trees

    @classmethod
    def fit(cls, x, y, seed, negative_ratio, tree_count=30):
        rng = np.random.default_rng(seed)
        pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
        if min(len(pos), len(neg)) == 0:
            raise ValueError("Training requires positive and negative examples")
        trees = []
        for _ in range(tree_count):
            p = rng.choice(pos, min(len(pos), 2200), replace=False)
            n = rng.choice(neg, min(len(neg), negative_ratio*len(p)), replace=False)
            nodes = []

            def grow(ids, depth):
                at = len(nodes)
                labels = y[ids]
                prob = labels.mean()
                nodes.append([-1, 0, at, at, prob])
                if depth >= 15 or len(ids) < 12 or prob in (0, 1):
                    return at
                local = rng.choice(ids, min(384, len(ids)), replace=False)
                cols = rng.integers(0, x.shape[1], 30)
                values = x[local[:, None], cols]
                # Sample cuts between two observed feature values.
                cuts = (values[rng.integers(len(local), size=len(cols)), np.arange(len(cols))]
                        + values[rng.integers(len(local), size=len(cols)), np.arange(len(cols))]) / 2
                low = values < cuts
                count = low.sum(axis=0)
                hits = low[y[local]].sum(axis=0)
                good = (count >= 3) & (count <= len(local)-3)
                if not good.any():
                    return at
                gain = (hits - count*y[local].mean())**2 / np.maximum(1, count*(len(local)-count))
                j = np.argmax(np.where(good, gain, -1.))
                split = x[ids, cols[j]] < cuts[j]
                if split.all() or not split.any():
                    return at
                left = grow(ids[split], depth+1)
                right = grow(ids[~split], depth+1)
                nodes[at] = [cols[j], cuts[j], left, right, prob]
                return at

            grow(np.concatenate([p, n]), 0)
            trees.append(np.asarray(nodes, np.float32))
        return cls(trees)

    def predict(self, x):
        result = np.zeros(len(x), np.float32)
        if not len(x):
            return result
        rows = np.arange(len(x))
        for tree in self.trees:
            node = np.zeros(len(x), dtype=int)
            for _ in range(16):
                rules = tree[node]
                col = rules[:, 0].astype(int)
                if np.all(col < 0):
                    break
                node = np.where(x[rows, col] < rules[:, 1], rules[:, 2], rules[:, 3]).astype(int)
            result += tree[node, 4]
        return result / len(self.trees)


def defect_features(app, reference):
    # A scene-relative representation reduces sensitivity to camera exposure.
    # Magnitudes also encode unusual panels whose contrast reverses between sites.
    if not len(app):
        return np.empty((0, app.shape[1]+2*len(RELATIVE)+12), np.float32)
    peer = reference[:, RELATIVE]
    med = np.median(peer, axis=0)
    residual = app[:, RELATIVE]-med
    floor = np.full(len(RELATIVE), .015)
    floor[np.isin(RELATIVE, [92,93,94,102,103,104])] = .5
    spread = np.maximum(floor, 1.4826*np.median(np.abs(peer-med), axis=0))
    z = np.clip(residual/spread, -12, 12)
    groups = ((0,12), (12,25), (25,37), (37,69), (85,95), (95,105))
    summaries = []
    for left, right in groups:
        values = np.abs(z[:, (RELATIVE>=left) & (RELATIVE<right)])
        summaries.extend([values.mean(axis=1), values.max(axis=1)])
    return np.column_stack([app, residual, z, *summaries]).astype(np.float32)


def reflect(features):
    # Mirroring the 40x40 rectified crop preserves all summary statistics,
    # and reverses the four columns of its 4x4 spatial feature grid.
    out = features.copy()
    out[:, 69:85] = features[:, 69:85].reshape(-1,4,4)[:, :, ::-1].reshape(-1,16)
    return out


class PanelModel:
    def __init__(self, panel, defect, relative, cases, texts, scale, mod):
        self.panel, self.defect, self.relative = panel, defect, relative
        self.cases, self.texts, self.scale, self.mod = cases, texts, scale, mod

    @classmethod
    def train(cls, cache, frames, mod):
        rng = np.random.default_rng(624)
        candidates, quality, samples, targets, cases, texts = [], [], [], [], [], []
        for frame in frames:
            with np.load(cache/f"{frame}_{mod}.npz", allow_pickle=False) as item:
                app, geom, iou = item["app"], item["geom"], item["iou"]
                gtapp, label, reason = item["gtapp"], item["label"], item["reasons"]
                best = iou.max(axis=0) if len(iou) else np.zeros(len(app))
                yes, no = np.flatnonzero(best >= .68), np.flatnonzero(best < .48)
                subset = np.r_[rng.choice(yes, min(80, len(yes)), replace=False),
                               rng.choice(no, min(90, len(no)), replace=False)]
                candidates.append(np.column_stack([geom[subset], app[subset]]))
                quality.append(best[subset] >= .68)
                if not len(gtapp):
                    continue
                gtapp = np.column_stack([gtapp, item["gtsal"]])
                feature = defect_features(gtapp, gtapp)
                good = np.flatnonzero(label & (reason != ""))
                vec = np.column_stack([feature[good], np.tile(item["context"], (len(good),1))])
                cases.append(vec)
                texts.extend(reason[good])
                samples.append(feature)
                targets.append(label)
                # Join real detector crops to the same annotation, to learn small
                # boundary errors that occur when running on raw images.
                if len(app):
                    selected = iou.argmax(axis=1)
                    valid = iou[np.arange(len(iou)), selected] >= .65
                    crop = np.column_stack([app[selected[valid]], item["matched_sal"][selected[valid]]])
                    samples.append(defect_features(crop, gtapp))
                    targets.append(label[valid])
        panel = Forest.fit(np.vstack(candidates), np.concatenate(quality), 140, 2, 24)
        x, y = np.vstack(samples), np.concatenate(targets)
        pos = np.flatnonzero(y)
        neg = np.flatnonzero(~y)
        aug = np.r_[pos, rng.choice(neg, min(len(neg), 5*len(pos)), replace=False)]
        defect = Forest.fit(np.vstack([x, reflect(x[aug])]), np.r_[y,y[aug]], 913, 6, 36)
        # A second vote uses only scene-normalized evidence, allowing transfer to
        # a new group whose raw brightness differs from the training defects.
        relative = Forest.fit(x[:, 105+len(RELATIVE):], y, 375, 4, 24)
        memory = np.vstack(cases)
        if not len(memory):
            raise ValueError(f"No text support examples for {mod}")
        scale = np.maximum(memory.std(axis=0), .025)
        return cls(panel, defect, relative, memory, np.asarray(texts), scale, mod)

    def retrieve(self, sample, context):
        vec = np.r_[sample, context]
        dist = np.minimum(((self.cases-vec)/self.scale)**2, 16.)
        # Compare the region appearance and the paired EO/IR scene separately.
        error = .80*dist[:, :-len(context)].mean(axis=1) + .20*dist[:, -len(context):].mean(axis=1)
        return str(self.texts[np.argmin(error)])

    def panel_scores(self, app, geom):
        return self.panel.predict(np.column_stack([geom, app]))

    @staticmethod
    def typical_area(geom, confidence):
        # Nearby modules usually have comparable areas. A consensus in log area
        # discourages abundant cell-grid fragments from voting as whole panels.
        if not len(geom):
            return None
        score = np.maximum(0., confidence-.15)**3 * np.exp(.50*geom[:,4])
        if score.sum() < 1e-9:
            return None
        centers = np.linspace(-8.5, -.8, 47)
        dist = (geom[:, 4, None] - centers)/.32
        weight = np.exp(-.5*dist**2)*score[:,None]
        best = np.argmax(weight.sum(axis=0))
        return float(np.average(geom[:,4], weights=weight[:,best]))

    def predict(self, polys, app, geom, context, image, expected, confidence):
        if not polys:
            return [], np.array([], dtype=int)
        if expected is not None:
            # Allow smaller partially visible panels when the polygon touches the frame.
            delta = geom[:,4] - expected
            edge = np.maximum(geom[:,9], geom[:,10])
            penalty = np.maximum(0., np.abs(delta)-.25-(delta<0)*edge*.64)
            odds = confidence.clip(.005,.995)/(1-confidence.clip(.005,.995))
            adjusted = odds * np.exp(1.4 - 2.8*penalty)
            confidence = adjusted/(1+adjusted)
        selected = np.flatnonzero(confidence >= PANEL_THRESHOLD)
        if not len(selected):
            return [], selected
        _, iou = overlap([polys[i] for i in selected], [polys[i] for i in selected])
        order = np.argsort(-confidence[selected], kind="stable")
        keep = selected[nms(iou, order, .40)][:500]
        detail = vision.saliency(image, [polys[i] for i in keep])
        regional = np.column_stack([app[keep], detail])
        samples = defect_features(regional, regional)
        votes = .5*self.defect.predict(samples) + .5*self.relative.predict(samples[:,105+len(RELATIVE):])
        results = []
        for j, idx in enumerate(keep):
            obj = {"label": "solar_panel"}
            # Round as Python numbers, keeping the public JSON compact.
            obj["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in polys[idx]]
            if votes[j] >= DEFECT_THRESHOLD[self.mod]:
                obj.update(label=ANOMALY[self.mod], reason=self.retrieve(samples[j], context))
            results.append(obj)
        return results, keep

    def save(self, path):
        arrays = dict(cases=self.cases, texts=self.texts, scale=self.scale, mod=np.array(self.mod))
        for name, forest in (("panel", self.panel), ("defect", self.defect), ("relative", self.relative)):
            for i, tree in enumerate(forest.trees):
                arrays[f"{name}_{i:03}"] = tree
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            forests = [Forest([d[k] for k in sorted(d.files) if k.startswith(name+"_")])
                       for name in ("panel", "defect", "relative")]
            return cls(*forests, d["cases"], d["texts"], d["scale"], str(d["mod"]))
