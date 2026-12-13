from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


EMBEDDING = 'Qwen/Qwen3-Embedding-0.6B'
REVISION = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
TASK = 'Given a search query, retrieve relevant marketplace listings by title'
CACHE = Path('.qwen_cache')


def load_embedding_model(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=REVISION)
    model = AutoModel.from_pretrained(
        model_id, revision=REVISION, use_safetensors=True,
        dtype=torch.bfloat16, device_map='cuda',
    ).eval()
    return tokenizer, model


def group_by_length(sequences):
    groups = {}
    for i, ids in enumerate(sequences):
        groups.setdefault(len(ids), []).append(i)
    return groups


def encode_texts(texts, tokenizer, model):
    sequences = tokenizer(texts, truncation=True, max_length=128)['input_ids']
    vectors = torch.zeros(len(texts), model.config.hidden_size, device=model.device)
    for length, rows in group_by_length(sequences).items():
        if length == 0:
            continue
        batch_size = min(1024, 8192 // length)
        for start in range(0, len(rows), batch_size):
            indices = rows[start:start + batch_size]
            inputs = torch.tensor([sequences[i] for i in indices], device=model.device)
            hidden = model(input_ids=inputs, use_cache=False).last_hidden_state[:, -1]
            vectors[indices] = torch.nn.functional.normalize(hidden.float(), dim=1)
    return vectors


def read_scores(path, keys, config):
    if path.exists():
        with np.load(path) as cache:
            if cache['config'] == config and np.array_equal(keys, cache['keys']):
                return cache['scores']


def save_scores(path, keys, config, scores):
    assert scores.shape == keys.shape and np.isfinite(scores).all()
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, keys=keys, config=config, scores=scores)
    temp.replace(path)


@torch.inference_mode()
def embedding_cosine(texts, keys, config, model_id, chunk_size=32768):
    tokenizer, model = load_embedding_model(model_id)
    query_ids, queries = pd.factorize(texts['query'])
    prompts = [f'Instruct: {TASK}\nQuery: {q}' for q in queries]
    query_vectors = encode_texts(prompts, tokenizer, model)

    title_ids, titles = pd.factorize(texts['title'])
    rows = np.argsort(title_ids)
    offsets = np.r_[0, np.bincount(title_ids).cumsum()]
    scores = np.full(len(texts), np.nan, dtype='float32')

    for start in range(0, len(titles), chunk_size):
        end = min(start + chunk_size, len(titles))
        indices = rows[offsets[start]:offsets[end]]
        path = CACHE / f'embedding_{start}.npz'
        part = read_scores(path, keys[indices], config)
        if part is None:
            vectors = encode_texts(titles[start:end].tolist(), tokenizer, model)
            doc_ids = title_ids[indices] - start
            similarity = (query_vectors[query_ids[indices]] * vectors[doc_ids]).sum(dim=1)
            part = similarity.cpu().numpy()
            save_scores(path, keys[indices], config, part)
        scores[indices] = part
        print(end, '/', len(titles), flush=True)
    return scores


def embedding_scores(train, valid, model_id=EMBEDDING):
    texts = pd.concat([train[['query', 'title']], valid[['query', 'title']]]).fillna('')
    keys = pd.util.hash_pandas_object(texts, index=False).to_numpy()
    config = REVISION + TASK
    path = CACHE / 'embedding.npz'
    scores = read_scores(path, keys, config)
    if scores is None:
        scores = embedding_cosine(texts, keys, config, model_id)
        save_scores(path, keys, config, scores)
    return np.split(scores, [len(train)])

