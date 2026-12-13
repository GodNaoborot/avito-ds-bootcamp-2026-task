import argparse
import base64
import hashlib
import zlib
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ['search_id', 'item_id']


def align_predictions(test_keys, predictions):
    if sorted(predictions.columns) != sorted([*KEYS, 'score']):
        raise ValueError('Нужны колонки search_id, item_id, score')
    for frame in (test_keys, predictions):
        if frame.empty or frame[KEYS].isna().any().any() or frame[KEYS].eq('').any().any():
            raise ValueError('Пропуски в идентификаторах')
        if frame.duplicated(KEYS).any():
            raise ValueError('Повтор пары search_id, item_id')
    if len(test_keys) != len(predictions):
        raise ValueError('Число прогнозов не совпало с числом кандидатов')
    aligned = test_keys[KEYS].merge(predictions, on=KEYS, how='left', validate='one_to_one')
    aligned['score'] = pd.to_numeric(aligned['score'], errors='coerce')
    if not np.isfinite(aligned['score'].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError('Отсутствует прогноз или встретилось некорректное значение')
    return aligned


def fingerprint(ordered):
    digest = hashlib.sha256()
    for search, item in ordered[KEYS].itertuples(index=False, name=None):
        pair = f'{len(search)}:{search}{len(item)}:{item}'
        digest.update(pair.encode('utf-8'))
    return digest.hexdigest()


def index_dtype(max_size):
    if max_size <= 256:
        return 'u1'
    if max_size <= 65536:
        return '<u2'
    return '<u4'


def pack_submission(candidates):
    ordered = candidates.sort_values(KEYS)
    groups = ordered.groupby('search_id', sort=False)
    dtype = index_dtype(groups.size().max())
    ordered['position'] = groups.cumcount()
    ranked = ordered.sort_values(['search_id', 'score', 'item_id'], ascending=[True, False, True])
    top = ranked.groupby('search_id', sort=False).head(10)
    indices = top['position'].to_numpy(dtype=dtype)
    payload = base64.b64encode(zlib.compress(indices.tobytes(), level=9)).decode('ascii')
    return f'BOOTCAMP-TOP10-1\n{fingerprint(ordered)}\n{payload}\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('submission', type=Path)
    parser.add_argument('--candidates', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    types = {key: str for key in KEYS}
    candidates = pd.read_csv(args.candidates, usecols=KEYS, dtype=types, keep_default_na=False)
    predictions = pd.read_csv(
        args.submission, dtype=types, keep_default_na=False, float_precision='round_trip'
    )
    packed = pack_submission(align_predictions(candidates, predictions))
    args.output.write_text(packed, encoding='ascii')


if __name__ == '__main__':
    main()

