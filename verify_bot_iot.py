"""Verify BoT-IoT classification without distributing individual predictions."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np


def prediction_digest(path):
    df = pd.read_csv(path).sort_values(['family', 'model', 'row_id'])
    return hashlib.sha256(df.to_csv(index=False, lineterminator='\n').encode()).hexdigest()


def verify(ref, candidate):
    ref, candidate = Path(ref), Path(candidate)
    expected = json.loads((ref / 'classification_reference.json').read_text())
    actual = json.loads((candidate / 'environment.json').read_text())
    assert actual['data_sha256'] == expected['data_sha256'], 'Data hash differs'
    pd.testing.assert_frame_equal(pd.read_csv(ref / 'dataset_counts.csv'), pd.read_csv(candidate / 'dataset_counts.csv'))
    cols = ['f1', 'macro_f1', 'precision', 'recall', 'fpr', 'tn', 'fp', 'fn', 'tp']
    a, b = [pd.read_csv(p / 'per_fold.csv').set_index(['family', 'model']).sort_index() for p in (ref, candidate)]
    assert a.index.equals(b.index), 'Fold/model mismatch'
    np.testing.assert_allclose(a[cols], b[cols], rtol=0, atol=1e-12)
    assert prediction_digest(candidate / 'predictions.csv') == expected['predictions_sha256'], 'Predictions differ'
    print('PASS: data hash, class counts, per-fold metrics and prediction digest match.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reference', default='results/bot_iot')
    p.add_argument('--candidate', required=True)
    a = p.parse_args()
    verify(a.reference, a.candidate)
