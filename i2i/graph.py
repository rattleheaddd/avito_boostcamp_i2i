"""граф взаимодействий внутри микрокатегории и региона"""

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from i2i.index import INDEX

DAY = 86_400
HOUR = 3_600
KEY = ["q", "i"]


def starts(values):
    return np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1].astype(np.int32)


def ranges(left, right):
    # разворачиваем набор полуинтервалов без цикла по покупателям
    counts = (right - left).astype(np.int64)
    owner = np.repeat(np.arange(len(left), dtype=np.int32), counts)
    offsets = left - np.cumsum(counts) + counts
    return owner, np.arange(len(owner), dtype=np.int32) + offsets.astype(np.int32)[owner]


def take_top(frame, name, size):
    # нулевой вес означает, что источник не предлагал этот объект
    return (frame.filter(pl.col(name) > 0)
            .sort(["q", name, "i"], descending=[False, True, False])
            .group_by("q").head(size)
            .with_columns(pl.int_range(1, pl.len() + 1).over("q").cast(pl.Int32).alias(name + "_rank")))


def dense_index(keys, wanted):
    pos = np.searchsorted(keys, wanted).astype(np.int32)
    if np.any(pos == len(keys)) or not np.array_equal(keys[pos], wanted):
        raise ValueError("Не найден просмотр исходного объявления")
    return pos


class Block:
    def __init__(self, day, part, queries):
        table = pl.read_parquet(INDEX / f"items{part}.parquet")
        events = pl.read_parquet(INDEX / f"events{part}.parquet")
        self.day = day
        self.cut = -day * DAY
        events = events.filter(pl.col("t") < self.cut)
        self.loc = table["location_id"].to_numpy()
        self.market = table["m"].to_numpy()
        self.ids = table["item_id"].to_numpy()
        self.size = len(self.ids)
        self.requests = queries
        self.anchor = queries.select("anchor_item_id").join(
            table.with_row_index("i").select("item_id", "i"),
            left_on="anchor_item_id", right_on="item_id", maintain_order="left"
        )["i"].to_numpy().astype(np.int32)
        self.n = len(self.anchor)
        self.q = np.arange(self.n, dtype=np.int32)
        self.at = (queries["anchor_view_offset_us"].to_numpy() // 1_000_000).astype(np.int32)
        self.u = events["u"].to_numpy()
        self.i = events["i"].to_numpy()
        self.t = events["t"].to_numpy()
        self.k = events["k"].to_numpy()
        # события в файле упорядочены по покупателю, объявлению и времени
        first = np.r_[0, np.flatnonzero((self.i[1:] != self.i[:-1]) | (self.u[1:] != self.u[:-1])) + 1]
        self.first = first.astype(np.int32)
        self.end = np.r_[self.first[1:], len(self.i)].astype(np.int32)
        self.item = self.i[first]
        stride = int(self.market.max()) + 1
        key = self.u[first].astype(np.int64) * stride + self.market[self.item]
        self.ptr = np.r_[starts(key), len(first)].astype(np.int32)
        self.length = np.diff(self.ptr)
        self.actor = np.repeat(np.arange(len(self.length), dtype=np.int32), self.length)
        self.user = dense_index(key[self.ptr[:-1]],
                                queries["user_id"].to_numpy().astype(np.int64) * stride + self.market[self.anchor])
        self.last = self.t[self.end - 1]
        self.begin = self.t[first]
        self.age = (self.cut - self.last) / np.float32(HOUR)
        self.views = self.count(self.k == 0)
        self.fav_t = self.latest(self.k == 1)
        self.msg_t = self.latest(self.k == 2)
        self.fav = self.fav_t > -10**8
        self.msg = self.msg_t > -10**8
        self.audience = self.by_item()
        self.qrow, self.pair = ranges(self.ptr[self.user], self.ptr[self.user + 1])
        self.pair_key = self.qrow.astype(np.int64) * self.size + self.item[self.pair]
        self.focus = self.pair[dense_index(self.pair_key, self.q.astype(np.int64) * self.size + self.anchor)]
        self.blocked = pl.DataFrame({"q": self.qrow, "i": self.item[self.pair]}).filter(
            self.msg[self.pair] | (self.item[self.pair] == self.anchor[self.qrow])
        )

    def count(self, mask):
        return np.add.reduceat(mask, self.first, dtype=np.int32)

    def latest(self, mask):
        return np.maximum.reduceat(np.where(mask, self.t, -10**9), self.first)

    def by_item(self, weight=None):
        return np.bincount(self.item, weights=weight, minlength=self.size).astype(np.float32)

    def matrix(self, weights, keep=None):
        row, col = self.actor, self.item
        if keep is not None:
            row, col, weights = row[keep], col[keep], weights[keep]
        return csr_matrix((weights.astype(np.float32), (row, col)), shape=(len(self.length), self.size))

    def inverted(self):
        # храним номера пар покупатель и объявление, включая нулевой индекс
        return csr_matrix((np.arange(len(self.item), dtype=np.int32), (self.item, self.actor)),
                          shape=(self.size, len(self.length)))

    def personal(self):
        p = self.pair
        score = (np.log1p(self.views[p]) + 4 * self.fav[p]) / (0.25 + self.age[p]) ** 0.35
        rows = pl.DataFrame({"q": self.qrow, "i": self.item[p], "personal": score.astype(np.float32)})
        return take_top(rows.join(self.blocked, on=KEY, how="anti"), "personal", 150)


def to_frame(matrix, name):
    matrix.eliminate_zeros()
    q = np.repeat(np.arange(matrix.shape[0], dtype=np.int32), np.diff(matrix.indptr))
    return pl.DataFrame({"q": q, "i": matrix.indices.astype(np.int32), name: matrix.data})


def keep_neighbors(matrix, count):
    matrix = matrix.tocsr()
    matrix.eliminate_zeros()
    for left, right in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        if right - left > count:
            values = matrix.data[left:right]
            best = np.argpartition(values, -count)[-count:]
            threshold = values[best].min()
            # фиксируем порядок соседей с равным сходством
            winners = np.flatnonzero(values >= threshold)
            if len(winners) > count:
                order = np.lexsort((matrix.indices[left:right][winners], -values[winners]))
                winners = winners[order[:count]]
            mask = np.ones(len(values), dtype=bool)
            mask[winners] = False
            values[mask] = 0
    matrix.eliminate_zeros()
    return matrix


def user_cf(b):
    # недавние соседи в точности по схеме предыдущего решения
    recent = b.last >= b.cut - 4 * DAY
    like = b.fav_t >= b.cut - 4 * DAY
    contact = b.msg_t >= b.cut - 4 * DAY
    strength = (1 + 2 * like + 6 * contact) / np.sqrt(1 + b.age / 24)
    votes = b.matrix(strength, recent)
    freq = np.bincount(votes.indices, minlength=b.size)
    profiles = votes.copy()
    profiles.data = np.sqrt(profiles.data) * (freq[profiles.indices] + 4).astype(np.float32) ** -0.28
    norm = np.sqrt(np.asarray(profiles.multiply(profiles).sum(axis=1)).ravel() + 2)
    profiles.data /= norm[b.actor[recent]]
    trans = profiles.T.tocsr()
    chunks = []
    for start in range(0, b.n, 256):
        buyers = b.user[start:start + 256]
        sim = profiles[buyers] @ trans
        sim.data[sim.indices == np.repeat(buyers, np.diff(sim.indptr))] = 0
        sim = keep_neighbors(sim, 60)
        sim.data **= 2
        chunks.append(sim)
    from scipy.sparse import vstack
    neighbors = vstack(chunks, format="csr")
    raw = to_frame(neighbors @ votes, "cf")
    scores = take_top(raw, "cf", 110).with_columns(
        (pl.col("cf") / pl.col("cf").sum().over("q")).alias("cf_share"))
    for name, mask in [("cf_msgs", contact), ("cf_favs", like)]:
        extra = to_frame(neighbors @ b.matrix(strength, mask), name)
        scores = scores.join(extra, on=KEY, how="left")
    return scores


def graph_slice(b, inv, lo, hi):
    anchors = b.anchor[lo:hi]
    q, idx = ranges(inv.indptr[anchors], inv.indptr[anchors + 1])
    q += lo
    src = inv.data[idx]
    # исключаем вклад самого покупателя при построении связей товаров
    valid = (b.actor[src] != b.user[q]) & (b.views[src] > 0)
    q, src = q[valid], src[valid]
    u = b.actor[src]
    row, dst = ranges(b.ptr[u], b.ptr[u + 1])
    src, q = src[row], q[row]
    valid = b.item[dst] != b.anchor[q]
    src, dst, q = src[valid], dst[valid], q[valid]
    if not len(q):
        return None
    i = b.item[dst]
    keys = q.astype(np.int64) * b.size + i
    order = keys.argsort(kind="stable")
    s = starts(keys[order])
    idx = order[s]
    items = i[idx]
    # каждая пара объявлений получает от одного покупателя не более одного голоса
    def total(weight):
        return np.add.reduceat(weight[order], s, dtype=np.float32)
    support = np.diff(np.r_[s, len(dst)]).astype(np.float32)
    scale = np.float32(1) / (b.length[b.actor[src]] + 2).astype(np.float32) ** 0.65
    fresh = 1 / (1 + np.maximum(b.age[src], b.age[dst]) / 72) ** 0.65
    diff = b.begin[dst] - b.begin[src]
    gap = np.minimum(np.abs(diff), np.abs(b.last[dst] - b.last[src]))
    gap = np.minimum(gap, np.minimum(np.abs(b.last[dst] - b.begin[src]), np.abs(b.begin[dst] - b.last[src])))
    forward = (diff > 0) & (diff <= 1800)
    near = gap <= 1800
    after = b.msg_t[dst] - b.begin[src]
    text = (after > 0) & (after <= DAY)
    damp = (b.audience[items] + 8) ** -0.42
    w = scale * fresh
    close = np.exp(-gap.astype(np.float32) / 480) * (1 + 0.6 * forward)
    vote = 1 + 1.5 * b.fav[dst] + 3 * b.msg[dst]
    return pl.DataFrame({
        "q": q[idx], "i": items, "shared": support,
        "cosine": support / np.sqrt((b.audience[items] + 1) * (b.audience[b.anchor[q[idx]]] + 1)),
        "itemcf": total(w * vote) * damp, "weighted": total(scale),
        "co_fav": total(scale * b.fav[dst]), "co_msg": total(scale * b.msg[dst]),
        "session": total(w * vote * close * near) * damp, "nearby": total(near),
        "forward": total(w * forward) * damp,
        "v2m": total(w * text) * damp, "v2m_count": total(text),
        "v2m_fast": total(w * text * (after <= 1800)),
    })


def graph(b):
    inv = b.inverted()
    result = []
    for lo in range(0, b.n, 192):
        frame = graph_slice(b, inv, lo, lo + 192)
        if frame is None:
            continue
        # объединяем списки без повторов, сохраняя признаки всех источников
        ranks = []
        for name, count in [("itemcf", 90), ("cosine", 50), ("session", 55), ("v2m", 35)]:
            ranks.append(take_top(frame.select(*KEY, name), name, count).drop(name))
        selected = ranks[0]
        for piece in ranks[1:]:
            selected = selected.join(piece, on=KEY, how="full", coalesce=True)
        result.append(selected.join(frame, on=KEY))
    if result:
        return pl.concat(result)
    cols = ["shared", "cosine", "itemcf", "weighted", "co_fav", "co_msg", "session",
            "nearby", "forward", "v2m", "v2m_count", "v2m_fast"]
    ranks = ["itemcf_rank", "cosine_rank", "session_rank", "v2m_rank"]
    return pl.DataFrame(schema={**dict.fromkeys(KEY + ranks, pl.Int32), **dict.fromkeys(cols, pl.Float32)})
