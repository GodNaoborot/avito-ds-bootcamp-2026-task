import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

from qwen_features import CACHE, TASK, group_by_length, read_scores, save_scores


RERANKER = 'Qwen/Qwen3-Reranker-4B'
REVISION = '22e683669bc0f0bd69640a1354a6d0aebcfeede5'


def sample_searches(df, count=500):
    targets = df.groupby('search_id')['target'].max()
    searches = targets[targets > 0].sample(count, random_state=42).index
    return df.loc[df['search_id'].isin(searches)].copy()


def load_reranker():
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(RERANKER, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        RERANKER, revision=REVISION, use_safetensors=True,
        quantization_config=quantization, dtype=torch.bfloat16, device_map='cuda',
    ).eval()
    return tokenizer, model


def reranker_inputs(pairs, tokenizer):
    prefix = (
        '<|im_start|>system\nJudge whether the Document meets the requirements based on '
        'the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        '<|im_end|>\n<|im_start|>user\n'
        f'<Instruct>: {TASK}\n<Query>:'
    )
    suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    texts = [f' {q}\n<Document>: {t}{suffix}' for q, t in pairs]
    return tokenizer.encode(prefix), tokenizer(texts)['input_ids']


def expand_prefix(cache, size):
    return DynamicCache([
        (layer.keys.expand(size, -1, -1, -1), layer.values.expand(size, -1, -1, -1))
        for layer in cache.layers
    ])


def score_batch(model, ids, cache, weights):
    tokens = torch.tensor(ids, device=model.device)
    past = expand_prefix(cache, len(ids))
    output = model.model(input_ids=tokens, past_key_values=past, use_cache=False)
    logits = output.last_hidden_state[:, -1].float() @ weights.T
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()


@torch.inference_mode()
def rerank_pairs(pairs, keys, config, batch_size=80):
    tokenizer, model = load_reranker()
    prefix, inputs = reranker_inputs(pairs, tokenizer)
    prompt = torch.tensor([prefix], device=model.device)
    cache = model.model(input_ids=prompt, use_cache=True).past_key_values
    answers = tokenizer.convert_tokens_to_ids(['no', 'yes'])
    weights = model.lm_head.weight[answers].float()

    scores = np.full(len(pairs), np.nan, dtype='float32')
    for length, rows in group_by_length(inputs).items():
        size = max(1, min(batch_size, 4096 // length))
        for start in range(0, len(rows), size):
            indices = rows[start:start + size]
            path = CACHE / f'rr_{length}_{start}.npz'
            part = read_scores(path, keys[indices], config)
            if part is None:
                ids = [inputs[i] for i in indices]
                part = score_batch(model, ids, cache, weights)
                save_scores(path, keys[indices], config, part)
            scores[indices] = part
    return scores


def reranker_scores(df):
    texts = df[['query', 'title']].fillna('')
    keys = pd.util.hash_pandas_object(texts, index=False).to_numpy()
    config = REVISION + TASK + 'nf4'
    path = CACHE / 'reranker_valid.npz'
    scores = read_scores(path, keys, config)
    if scores is None:
        codes, pairs = pd.factorize(pd.MultiIndex.from_frame(texts))
        unique_keys = keys[~texts.duplicated()]
        scores = rerank_pairs(pairs, unique_keys, config)[codes]
        save_scores(path, keys, config, scores)
    return scores

