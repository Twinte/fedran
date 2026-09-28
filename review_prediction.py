"""Independently recalculate frozen evaluation forecasts, errors and primary interval."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def balanced_error(rows):
    # Equal family, condition and positive-alpha weights, within one seed.
    families = sorted({r['family'] for r in rows})
    return float(np.mean([
        np.mean([
            np.mean([abs(float(r['predicted']) - float(r['observed']))
                     for r in rows if r['family'] == family and r['condition'] == condition])
            for condition in sorted({r['condition'] for r in rows if r['family'] == family})])
        for family in families]))


def review(root):
    from prediction.audit import audit
    from prediction.freeze import verify_frozen
    from prediction.io import checked_complete
    manifest, outcomes, checks = audit(root)
    assert manifest['stage'] == 'evaluation' and not manifest['config'].get('smoke')
    assert checked_complete(root / 'analysis')
    frozen = verify_frozen(Path(manifest['frozen_evaluation']['development_artifact']))
    assert frozen == manifest['frozen_evaluation']
    model_path = Path(frozen['development_artifact']) / 'frozen/models.json'
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == frozen['models_sha256']
    models = json.loads(model_path.read_text())
    predictions = read_csv(root / 'analysis/predictions.csv')
    index = {(r['seed'], r['condition'], r['alpha'], r['horizon']): r for r in outcomes}
    expected = len(outcomes) * len(manifest['config']['models']) * 2
    assert len(predictions) == expected
    seen = set()
    for row in predictions:
        key = (int(row['seed']), row['condition'], float(row['alpha']), int(row['horizon']))
        unique = key + (row['model'], row['target'])
        assert unique not in seen
        seen.add(unique)
        outcome = index[key]
        assert np.isclose(float(row['observed']), outcome[row['target']], atol=1e-10, rtol=0)
        model = models[f"{key[3]}/{row['target']}/{row['model']}"]['fit']
        alpha = key[2]
        if alpha == 0:
            value = 0.
        elif row['model'] == 'P0':
            value = model['alpha_means'][str(alpha)]
        else:
            vector = []
            for column in model['columns']:
                if column == 'alpha':
                    value = alpha
                elif column == 'alpha_squared':
                    value = alpha * alpha
                elif column.startswith('alpha*'):
                    feature = outcome[column[6:]]
                    value = np.nan if feature is None else alpha * feature
                else:
                    value = np.nan if outcome[column] is None else outcome[column]
                vector.append(value)
            vector = np.array(vector)
            means = np.array(model['means'])
            vector = np.where(np.isnan(vector), means, vector)
            value = float(((vector - means) / model['scale']) @ model['coefficients'] + model['intercept'])
        assert np.isclose(value, float(row['predicted']), atol=1e-9, rtol=0), unique
    seed_metrics = []
    for seed in frozen['seeds']:
        for horizon in frozen['horizons']:
            for target in ('C', 'G'):
                for model in manifest['config']['models']:
                    for scope in ('shifted', 'noise', 'blur', 'label', 'control'):
                        group = [r for r in predictions if int(r['seed']) == seed
                                 and int(r['horizon']) == horizon and r['target'] == target
                                 and r['model'] == model and float(r['alpha']) > 0
                                 and (r['family'] != 'control' if scope == 'shifted' else r['family'] == scope)]
                        seed_metrics.append(dict(seed=seed, horizon=horizon, target=target,
                                                 model=model, scope=scope, mae=balanced_error(group)))
    metric_index = {(r['seed'], r['horizon'], r['target'], r['model'], r['scope']): r['mae'] for r in seed_metrics}
    original = read_csv(root / 'analysis/seed_metrics.csv')
    assert len(original) == len(seed_metrics)
    for row in original:
        key = (int(row['seed']), int(row['horizon']), row['target'], row['model'], row['scope'])
        assert np.isclose(metric_index[key], float(row['mae']), atol=1e-10, rtol=0)
    differences = [metric_index[s, 30, 'C', 'P1', 'shifted'] - metric_index[s, 30, 'C', 'P2', 'shifted']
                   for s in frozen['seeds']]
    mean = float(np.mean(differences))
    half = float(t.ppf(.975, len(differences)-1) * np.std(differences, ddof=1) / np.sqrt(len(differences)))
    inference = json.loads((root / 'analysis/inference.json').read_text())
    assert np.allclose(inference['ci95'], [mean-half, mean+half], atol=1e-10, rtol=0)
    assert inference['exceeds_margin'] == (mean-half > frozen['margin_pp'])
    summary = dict(artifact=str(root), audit_checks=len(checks), independently_verified_predictions=len(predictions),
                   independently_verified_seed_metrics=len(seed_metrics), n_seeds=len(differences),
                   primary_difference_pp=mean, ci95=[mean-half, mean+half],
                   exceeds_margin=mean-half > frozen['margin_pp'], margin_pp=frozen['margin_pp'],
                   positive_seed_differences=sum(x > 0 for x in differences),
                   primary_seed_differences=differences)
    out = root / 'review'
    out.mkdir(exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (out / 'seed_metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(seed_metrics[0]))
        writer.writeheader(); writer.writerows(seed_metrics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, target, title in zip(axes, ('C', 'G'), ('Additional source-retention cost', 'Destination-accuracy gain')):
        for model in manifest['config']['models']:
            means = [np.mean([r['mae'] for r in seed_metrics if r['horizon'] == h
                              and r['target'] == target and r['model'] == model and r['scope'] == 'shifted'])
                     for h in frozen['horizons']]
            ax.plot(frozen['horizons'], means, marker='o', label=model)
        ax.set(title=title, xlabel='Prediction horizon (rounds)', ylabel='Seed-mean absolute error (pp)', xticks=frozen['horizons'])
        ax.grid(alpha=.2)
    axes[1].legend()
    fig.suptitle('Frozen independent evaluation: 12 seed blocks\nDescriptive means; primary inference is the paired C30 contrast')
    fig.savefig(out / 'prediction_errors.png', dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact', type=Path)
    review(parser.parse_args().artifact.resolve())
