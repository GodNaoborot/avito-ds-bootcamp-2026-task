import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize


numeric_cols = [
    'day', 'pctr', 'price', 'item_age_days',
    'user_views_7d', 'user_item_views_7d', 'user_logcat_views_7d',
    'user_item_hours_since_view', 'user_logcat_view_share_7d',
    'user_logcat_hours_since_view', 'user_logcat_median_view_price_7d',
    'price_vs_user_logcat_median_7d',
]
cat_features = ['category', 'location_id']
model_features = [col for col in numeric_cols if col != 'day'] + [
    'user_known', 'user_history_present', *cat_features
]
required_cols = [
    'query',
    'title',
    'user_known',
    'user_history_present',
    'user_views_7d',
    'user_item_views_7d',
    'user_logcat_views_7d'
]


def search_group_stats(groups):
    stats = groups.agg(['mean', 'min', 'max'])
    stats['std'] = groups.std(ddof=0)
    quantiles = groups.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    quantiles.columns = ['q10', 'q25', 'q50', 'q75', 'q90']
    stats = stats.join(quantiles)
    stats['range'] = stats['max'] - stats['min']
    stats['iqr'] = stats['q75'] - stats['q25']
    return stats


def relative_features(df, column, ascending):
    groups = df.groupby('search_id', sort=False)[column]
    values = df[column]
    features = search_group_stats(groups).reindex(df['search_id'])
    features.index = df.index
    features['rank'] = groups.rank(ascending=ascending, method='min')
    features['percentile'] = groups.rank(pct=True)
    features['diff_mean'] = values - features['mean']
    features['diff_median'] = values - features['q50']
    return features


def finalize_group_features(features, prefix):
    std = features['std']
    features['zscore'] = features['diff_mean'].div(std.where(std > 0)).fillna(0)
    return features.add_prefix(prefix).astype('float32')


def build_pctr_features(df):
    features = relative_features(df, 'pctr', ascending=False)
    features['gap_to_max'] = features['max'] - df['pctr']
    return finalize_group_features(features, 'pctr_')


def build_price_features(df):
    price = df['price']
    features = relative_features(df, 'price', ascending=True)
    features.insert(features.columns.get_loc('rank'), 'is_zero', price.eq(0))
    features['gap_to_min'] = price - features['min']
    features['log_vs_median'] = np.log1p(price) - np.log1p(features['q50'])
    return finalize_group_features(features, 'price_')


def tokenize(text):
    text = text.lower().replace('ё', 'е').replace('[скрыто]', ' ')
    return re.findall(r'[a-zа-я0-9]+', text)


def popular_words(titles, top_n=40):
    counts = Counter()
    for title in titles.dropna():
        words = dict.fromkeys(tokenize(title))
        counts.update(word for word in words if len(word) > 1 and not word.isdigit())

    vocabulary = pd.DataFrame(counts.most_common(top_n), columns=['word', 'shows'])
    vocabulary['share_pct'] = (100 * vocabulary['shows'] / len(titles)).round(2)
    return vocabulary


def text_stats(query, title, popular):
    common = query & title
    return (
        len(query), len(title), len(common),
        len(common) / max(len(query), 1),
        len(common) / max(len(title), 1),
        len(common) / max(len(query | title), 1),
        bool(query) and query <= title,
        sum(word.isdigit() for word in common),
        len(title & popular), len(common & popular),
    )


def build_text_features(df, vocabulary):
    words = vocabulary['word'].tolist()
    positions = {word: i for i, word in enumerate(words)}
    popular = set(words)
    columns = [
        'query_unique_words', 'title_unique_words', 'common_words',
        'query_coverage', 'title_coverage', 'word_jaccard', 'all_query_words',
        'matching_numbers', 'popular_title_words', 'popular_common_words',
    ]
    flags = np.zeros((len(df), len(words)), dtype='uint8')
    stats = np.empty((len(df), len(columns)), dtype='float32')

    queries = df['query'].fillna('')
    query_tokens = {q: set(tokenize(q)) for q in queries.unique()}
    for i, (query, title) in enumerate(zip(queries, df['title'].fillna(''))):
        tokens = set(tokenize(title))
        for word in tokens & popular:
            flags[i, positions[word]] = 1
        stats[i] = text_stats(query_tokens[query], tokens, popular)

    binary = pd.DataFrame(flags, index=df.index, columns=['title_has_' + w for w in words])
    numeric = pd.DataFrame(stats, index=df.index, columns=columns)
    return pd.concat([binary, numeric], axis=1)


def normalize_text(text):
    return ' '.join(tokenize(text))


def fit_tfidf(df):
    documents = pd.concat([df['query'], df['title']]).dropna().unique()
    words = TfidfVectorizer(
        tokenizer=tokenize, token_pattern=None, lowercase=False, dtype=np.float32,
    )
    trigrams = TfidfVectorizer(
        analyzer='char', ngram_range=(3, 3), preprocessor=normalize_text, dtype=np.float32,
    )
    return words.fit(documents), trigrams.fit(documents)


def pair_similarities(df, vectorizer, batch_size=50_000):
    query_ids, queries = pd.factorize(df['query'].fillna(''))
    query_vectors = vectorizer.transform(queries)
    cosine = np.empty(len(df), dtype='float32')
    coverage = np.empty(len(df), dtype='float32')

    for start in range(0, len(df), batch_size):
        batch = slice(start, start + batch_size)
        query = query_vectors[query_ids[batch]]
        title = vectorizer.transform(df['title'].iloc[batch].fillna(''))
        common = query.multiply(title).tocsr()
        cosine[batch] = np.asarray(common.sum(axis=1)).ravel()
        coverage[batch] = np.diff(common.indptr) / np.maximum(np.diff(query.indptr), 1)

    return cosine.clip(0, 1), coverage


def build_tfidf_features(df, words, trigrams):
    word_similarity, _ = pair_similarities(df, words)
    trigram_similarity, coverage = pair_similarities(df, trigrams)
    return pd.DataFrame({
        'tfidf_word_cosine': word_similarity,
        'tfidf_trigram_cosine': trigram_similarity,
        'trigram_query_coverage': coverage,
    }, index=df.index)


def fit_word2vec(df):
    from gensim.models import Word2Vec

    queries = df.loc[~df['search_id'].duplicated(), 'query']
    titles = df['title'].drop_duplicates()
    documents = pd.concat([queries, titles]).dropna()
    sentences = [tokenize(text) for text in documents]
    model = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=3,
        sg=0,
        epochs=5,
        workers=1,
        seed=42,
    )
    return model.wv


def word2vec_cosine(df, vectors, batch_size=25_000, idf=None):
    vectorizer = CountVectorizer(
        vocabulary=vectors.key_to_index, tokenizer=tokenize,
        token_pattern=None, lowercase=False, dtype=np.float32,
    )
    matrix = vectors.vectors if idf is None else vectors.vectors * idf[:, None]
    query_ids, queries = pd.factorize(df['query'].fillna(''))
    query_vectors = normalize(vectorizer.transform(queries) @ matrix)
    scores = np.empty(len(df), dtype='float32')

    for start in range(0, len(df), batch_size):
        batch = slice(start, start + batch_size)
        titles = df['title'].iloc[batch].fillna('')
        title_vectors = normalize(vectorizer.transform(titles) @ matrix)
        scores[batch] = np.einsum('ij,ij->i', query_vectors[query_ids[batch]], title_vectors)

    return scores.clip(-1, 1)


def build_ranker_features(df, vocabulary, tfidf_models, vectors):
    features = pd.concat([
        df[model_features],
        build_pctr_features(df),
        build_price_features(df),
        build_text_features(df, vocabulary),
        build_tfidf_features(df, *tfidf_models),
    ], axis=1)
    features['word2vec_cosine'] = word2vec_cosine(df, vectors)
    assert features.shape == (len(df), 105)
    assert features.index.equals(df.index)
    assert features['word2vec_cosine'].between(-1, 1).all()
    assert not {'target', 'day', 'item_id', 'search_id'}.intersection(features)
    return features


def fit_text_models(df):
    vectors = fit_word2vec(df)
    assert np.isfinite(vectors.vectors).all()
    return popular_words(df['title']), fit_tfidf(df), vectors


def prepare_training_data(df, text_models):
    features = build_ranker_features(df, *text_models)
    features['search_id'] = df['search_id']
    features['target'] = df['target']
    return features
