"""
Fuzzy Inference System Mamdani - identik dengan SEL 8.1 notebook TUBES_KB_Kelompok6_v2.ipynb.
Parameter dibaca dari models/fuzzy_config.json bila ada (nilai default di bawah = nilai notebook).
Input 1: prediksi daya P(t+1) [kW, 0-7]; Input 2: dP = P(t+1) - P_aktual(t) [kW, -2..2]
Output: indeks status 0-100 (5 himpunan); AND = min, implikasi min, agregasi max, centroid.
"""
import json
from pathlib import Path
import numpy as np

LEVELS = ['Very Low', 'Low', 'Normal', 'High', 'Peak']
DELTAS = ['Decreasing', 'Steady', 'Increasing']
DEFAULT_P = {'Very Low': [0.0, 0.0, 0.25, 0.45], 'Low': [0.30, 0.60, 0.95], 'Normal': [0.80, 1.25, 1.80],
             'High': [1.60, 2.30, 3.20], 'Peak': [2.80, 3.80, 7.00, 7.00]}
DEFAULT_D = {'Decreasing': [-2.0, -2.0, -0.60, -0.10], 'Steady': [-0.25, 0.0, 0.25], 'Increasing': [0.10, 0.60, 2.0, 2.0]}
DEFAULT_O = {'Very Low': [0.0, 0.0, 12.0, 25.0], 'Low': [18.0, 32.0, 48.0], 'Normal': [40.0, 52.0, 68.0],
             'High': [60.0, 74.0, 88.0], 'Peak': [80.0, 92.0, 100.0, 100.0]}
DEFAULT_THRESH = [(20, 'Very Low'), (40, 'Low'), (62, 'Normal'), (80, 'High'), (101, 'Peak')]
COLORS = {'Very Low': '#2ca02c', 'Low': '#1f77b4', 'Normal': '#ff7f0e', 'High': '#d62728', 'Peak': '#7f1416'}
RECOMMEND = {
    'Very Low': 'Konsumsi sangat rendah (malam/rumah kosong). Tidak perlu tindakan.',
    'Low': 'Beban dasar (kulkas, perangkat standby). Kondisi aman.',
    'Normal': 'Aktivitas rumah tangga normal. Beban dalam batas wajar.',
    'High': 'Beberapa peralatan besar menyala bersamaan. Pantau dan hindari menambah beban.',
    'Peak': 'Beban puncak. Tunda pemakaian peralatan yang tidak mendesak (mesin cuci, pemanas air, oven).',
}


def trimf(x, p):
    a, b, c = p
    x = np.asarray(x, dtype=float); y = np.zeros_like(x)
    m = (x >= a) & (x <= b) & (b > a); y[m] = (x[m] - a) / (b - a)
    m = (x > b) & (x <= c) & (c > b); y[m] = (c - x[m]) / (c - b)
    y[x == b] = 1.0
    return np.clip(y, 0, 1)


def trapmf(x, p):
    a, b, c, d = p
    x = np.asarray(x, dtype=float); y = np.zeros_like(x)
    m = (x >= a) & (x < b) & (b > a); y[m] = (x[m] - a) / (b - a)
    y[(x >= b) & (x <= c)] = 1.0
    m = (x > c) & (x <= d) & (d > c); y[m] = (d - x[m]) / (d - c)
    return np.clip(y, 0, 1)


def mf(x, p):
    return trimf(x, p) if len(p) == 3 else trapmf(x, p)


class MamdaniFuzzyLoadSystem:
    STATUS = LEVELS
    STATUS_COLOR = COLORS

    def __init__(self, use_delta=True, config_path='models/fuzzy_config.json'):
        self.use_delta = use_delta
        self.MF_P, self.MF_D, self.MF_O = dict(DEFAULT_P), dict(DEFAULT_D), dict(DEFAULT_O)
        self.THRESH, self.RECOMMEND = list(DEFAULT_THRESH), dict(RECOMMEND)
        p = Path(config_path)
        if p.exists():
            try:
                cfg = json.loads(p.read_text(encoding='utf-8'))
                self.MF_P = cfg['inputs']['power_kw']['categories']
                self.MF_D = cfg['inputs']['delta_kw']['categories']
                out = cfg['output']['demand_status']
                self.MF_O = out.get('categories', self.MF_O)
                self.THRESH = [tuple(t) for t in out.get('thresholds', self.THRESH)]
                self.RECOMMEND = out.get('recommendations', self.RECOMMEND)
            except (KeyError, ValueError, TypeError):
                pass   # file lain/format lama -> pakai nilai default notebook
        self.p_universe = np.linspace(0, 7, 701)
        self.delta_universe = np.linspace(-2, 2, 401)
        self.out_universe = np.linspace(0, 100, 1001)
        self.out_curves = {k: mf(self.out_universe, v) for k, v in self.MF_O.items()}
        self.rules = []
        for i, lv in enumerate(LEVELS):
            self.rules += [(lv, 'Decreasing', LEVELS[max(i - 1, 0)]), (lv, 'Steady', lv),
                           (lv, 'Increasing', LEVELS[min(i + 1, 4)])]

    def classify(self, score):
        return next(s for t, s in self.THRESH if score < t)

    def evaluate(self, power_kw, delta_kw):
        P = float(np.clip(power_kw, 0, 7)); D = float(np.clip(delta_kw, -2, 2)) if self.use_delta else 0.0
        mp = {k: float(mf([P], v)[0]) for k, v in self.MF_P.items()}
        md = ({k: float(mf([D], v)[0]) for k, v in self.MF_D.items()} if self.use_delta
              else {'Decreasing': 0.0, 'Steady': 1.0, 'Increasing': 0.0})
        agg, fired = np.zeros_like(self.out_universe), []
        for pc, dc, oc in self.rules:
            w = min(mp[pc], md[dc])
            if w > 0:
                agg = np.maximum(agg, np.minimum(w, self.out_curves[oc]))
                fired.append({'rule': f'IF P is {pc} AND ΔP is {dc} THEN Status is {oc}', 'weight': round(w, 4)})
        score = 50.0 if agg.sum() == 0 else float((self.out_universe * agg).sum() / agg.sum())
        status = self.classify(score)
        return {'power_kw': round(P, 4), 'delta_kw': round(D, 4), 'fuzzy_score': round(score, 2),
                'demand_status': status, 'color': COLORS[status], 'recommendation': self.RECOMMEND.get(status, RECOMMEND[status]),
                'membership_P': mp, 'membership_dP': md, 'aggregated': agg,
                'active_rules': sorted(fired, key=lambda r: -r['weight'])}

    def surface(self, n_p=71, n_d=41):
        Ps, Ds = np.linspace(0, 7, n_p), np.linspace(-2, 2, n_d)
        S = np.array([[self.evaluate(p, d)['fuzzy_score'] for p in Ps] for d in Ds])
        return Ps, Ds, S
