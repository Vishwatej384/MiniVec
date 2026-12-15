import faiss
import hnswlib

from minivec.core.distance import prepare


class native:
    def __init__(self, name, x, m):
        self.metric = m
        self.faiss = name == "FAISS"
        x = prepare(x, m)
        n, d = x.shape
        if self.faiss:
            faiss.omp_set_num_threads(1)
            self.idx = (faiss.IndexFlatL2 if m == "l2" else faiss.IndexFlatIP)(d)
            self.idx.add(x)
        else:
            self.idx = hnswlib.Index(space="l2" if m == "l2" else "ip", dim=d)
            self.idx.init_index(
                max_elements=n, M=12, ef_construction=48, random_seed=42
            )
            self.idx.add_items(x, num_threads=1)

    def search(self, q, k, effort):
        q = prepare(q, self.metric)[None, :]
        if self.faiss:
            d, i = self.idx.search(q, k)
        else:
            self.idx.set_ef(effort)
            i, d = self.idx.knn_query(q, k=k, num_threads=1)
        return i[0], d[0]
