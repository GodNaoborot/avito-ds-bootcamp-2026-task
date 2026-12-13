from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from features import (
    build_ranker_features, cat_features, fit_text_models, prepare_training_data, required_cols,
)
from pack_submission import align_predictions, pack_submission


def train_ranker(train):
    text_models = fit_text_models(train)
    matrix = prepare_training_data(train, text_models)
    if not matrix['search_id'].is_monotonic_increasing:
        matrix = matrix.sort_values('search_id', kind='stable')
    labels = matrix.pop('target')
    groups = matrix.pop('search_id')
    pool = Pool(matrix, label=labels, group_id=groups, cat_features=cat_features, thread_count=4)
    model = CatBoostRanker(
        loss_function='LambdaMart:metric=NDCG;top=10;type=Base',
        eval_metric='NDCG:top=10;type=Base',
        iterations=66,
        depth=6,
        learning_rate=0.1,
        random_seed=42,
        thread_count=7,
        allow_writing_files=False,
        verbose=20,
    )
    model.fit(pool)
    return model, text_models


def predict(test, model, text_models):
    features = build_ranker_features(test, *text_models)
    if list(features.columns) != model.feature_names_:
        raise ValueError('Признаки обучения и теста не совпали')
    predictions = test[['search_id', 'item_id']].copy()
    predictions['score'] = model.predict(features, thread_count=4)
    if not np.isfinite(predictions['score']).all():
        raise ValueError('В прогнозах есть NaN или бесконечность')
    return predictions


def main():
    train = pd.read_csv('train.csv.gz').dropna(subset=required_cols)
    print('Строк для обучения', len(train), flush=True)
    model, text_models = train_ranker(train)
    test = pd.read_csv('test.csv.gz', dtype={'search_id': str, 'item_id': str})
    if train['day'].max() >= test['day'].min() or train['search_id'].isin(test['search_id']).any():
        raise ValueError('Проверьте разделение train и test')
    del train
    predictions = predict(test, model, text_models)
    aligned = align_predictions(test[['search_id', 'item_id']], predictions)
    packed = pack_submission(aligned)
    aligned.to_csv('submission.csv', index=False)
    Path('submission-top10.txt').write_text(packed, encoding='ascii')
    print('Строк в прогнозе', len(aligned))
    print('Выдач', aligned['search_id'].nunique())


if __name__ == '__main__':
    main()

