"""Cross-check TypeScript output with native Faiss using the same trained tables."""
import json
import sys
import faiss
import numpy as np

faiss.omp_set_num_threads(1)
data = json.load(sys.stdin)
d, m, k = data['d'], data['M'], data['k']


def rows(values):
    return np.asarray(values, dtype='float32').reshape(-1, d)


def check_results(case, index, queries):
    scores, labels = index.search(queries, k)
    np.testing.assert_array_equal(labels.ravel(), case['labels'])
    np.testing.assert_allclose(scores.ravel(), case['distances'], rtol=2e-5, atol=3e-6)
    return labels


base, query = rows(data['base']), rows(data['query'])
print(f'Native Faiss {faiss.__version__}')
for case in data['flat']:
    metric = case['metric']
    vectors, queries = base.copy(), query.copy()
    if metric == 'cosine':
        faiss.normalize_L2(vectors)
        faiss.normalize_L2(queries)
    index = faiss.IndexFlatL2(d) if metric == 'l2' else faiss.IndexFlatIP(d)
    index.add(vectors)
    truth = check_results(case, index, queries)
    mapped = faiss.IndexIDMap2(faiss.IndexFlatL2(d) if metric == 'l2' else faiss.IndexFlatIP(d))
    mapped.add_with_ids(vectors, np.array(data['signedIds'], dtype='int64'))
    signed = case['signed']
    assert all(signed['valid'])
    signed['labels'] = np.array(signed['labels'], dtype='int64')
    mapped_hits = check_results(signed, mapped, np.concatenate([queries, vectors[:6]]))
    if metric != 'ip':
        np.testing.assert_array_equal(mapped_hits[-6:, 0], np.array(data['signedIds'][:6], dtype='int64'))
    graph = np.array(case['graph']).reshape(-1, k)
    recall = sum(len(set(a) & set(b)) for a, b in zip(graph, truth)) / truth.size
    assert recall >= 0.95, (metric, recall)
    print(f'{metric} flat and signed scores and labels matched, HNSW recall@{k} {recall:.3f}')

for case in data['pq']:
    pq = faiss.ProductQuantizer(d, m, case['nbits'])
    faiss.copy_array_to_vector(np.array(case['centroids'], dtype='float32'), pq.centroids)
    codes = pq.compute_codes(base)
    np.testing.assert_array_equal(codes.ravel(), case['codes'])
    np.testing.assert_array_equal(pq.decode(codes).ravel(), case['decoded'])
print('PQ codes and decoded vectors matched at all widths from 1 to 8 bits')

for case in data['ivf']:
    vectors, queries = base, query
    if case['opq']:
        r = np.array(case['rotation']).reshape(d, d)
        np.testing.assert_allclose(r @ r.T, np.eye(d), atol=1e-10)
        vectors = np.ascontiguousarray(base @ r.T, dtype='float32')
        queries = np.ascontiguousarray(query @ r.T, dtype='float32')
    metric = faiss.METRIC_L2 if case['metric'] == 'l2' else faiss.METRIC_INNER_PRODUCT
    coarse = faiss.IndexFlat(d, metric)
    coarse.add(rows(case['centers']))
    index = faiss.IndexIVFPQ(coarse, d, case['nlist'], m, case['nbits'], metric)
    faiss.copy_array_to_vector(np.array(case['centroids'], dtype='float32'), index.pq.centroids)
    index.is_trained = True
    index.nprobe = case['nprobe']
    index.add(vectors)
    codes = np.zeros((len(vectors), index.code_size), dtype='uint8')
    lists = np.full(len(vectors), -1)
    for cell in range(index.nlist):
        n = index.invlists.list_size(cell)
        if n:
            ids = faiss.rev_swig_ptr(index.invlists.get_ids(cell), n)
            packed = faiss.rev_swig_ptr(index.invlists.get_codes(cell), n * index.code_size)
            codes[ids] = packed.reshape(n, -1)
            lists[ids] = cell
    np.testing.assert_array_equal(codes.ravel(), case['codes'])
    np.testing.assert_array_equal(lists, case['lists'])
    check_results(case, index, queries)
    print(f"IVF-PQ {case['metric']}, OPQ {bool(case['opq'])} lists, residual codes and results matched")
