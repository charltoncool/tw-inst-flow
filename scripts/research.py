"""法人買賣超訊號回測（事件研究）。

規則：
- 訊號在 D 日收盤後公布，最快 D+1 收盤買進（進場價 = D+1 收盤）。
- 持有 H 個交易日後收盤賣出；報酬用還原報酬（除權息不算成下跌）。
- 超額報酬 = 個股報酬 − 同期大盤（上市比加權指數、上櫃比櫃買指數）。
- 交易成本：手續費 0.1425%×2×6 折 + 證交稅 0.3% ≈ 0.47%，從個股報酬扣除。
- 統計顯著性用「每日平均」序列計算，避免同一天多檔股票互相重疊造成高估。
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
COST = 0.001425 * 2 * 0.6 + 0.003
HS = [1, 3, 5, 10, 20]


def load():
    rk = pd.read_csv(os.path.join(RAW, 'top20_all.csv'), dtype=str, keep_default_na=False)
    mkt = pd.read_csv(os.path.join(RAW, 'market_all.csv'), dtype={'日期': str}).sort_values('日期').reset_index(drop=True)
    px = pd.read_csv(os.path.join(RAW, 'px.csv'), dtype={'date': str, 'code': str}).drop_duplicates(['date', 'code'], keep='last')
    days = list(mkt['日期'])
    pos = {d: i for i, d in enumerate(days)}
    rk = rk[rk['日期'].isin(pos)].copy()
    rk['i'] = rk['日期'].map(pos)
    for c in ['張數排名', '金額排名', '買賣超股數', '收盤價']:
        rk[c] = pd.to_numeric(rk[c], errors='coerce')
    px['r'] = px['chg'] / (px['close'] - px['chg'])
    cl = px.pivot(index='date', columns='code', values='close').reindex(days)
    rr = px.pivot(index='date', columns='code', values='r').reindex(days).fillna(0)
    adj = (1 + rr).cumprod().where(cl.ffill().notna())
    mkt['外資淨'] = mkt['上市外資元'] + mkt['上櫃外資元'].fillna(0)
    return rk, mkt, days, adj


class Panel:
    def __init__(self):
        self.rk, self.mkt, self.days, self.adj = load()
        self.A = self.adj.values
        self.col = {c: j for j, c in enumerate(self.adj.columns)}
        self.idx = {'上市': self.mkt['加權指數'].values.astype(float), '上櫃': self.mkt['櫃買指數'].values.astype(float)}
        self.n = len(self.days)
        # 等權基準：每個持有窗口內，所有有價格個股的平均報酬（扣掉的是「同期一般個股」而不是加權指數）
        self.ew_cache = {}
        # 名單成員矩陣：(法人, 方向) -> set of (i, code)
        self.member = {}
        for (inst, side), g in self.rk.groupby(['法人', '方向']):
            self.member[(inst, side)] = set(zip(g['i'], g['代號']))
        self.market_of = dict(zip(self.rk['代號'], self.rk['市場']))

    def streak(self, inst, side):
        """每筆 (i, code) 已連續上榜幾天（含當天）。"""
        m = self.member[(inst, side)]
        out = {}
        for i, c in sorted(m):
            out[(i, c)] = out.get((i - 1, c), 0) + 1
        return out

    def fwd(self, ev, H):
        """ev: DataFrame with i, 代號, 市場 → 加上 ret, exc 欄位（已扣成本）。"""
        i = ev['i'].values
        j = ev['代號'].map(lambda c: self.col.get(c, -1)).values
        e, x = i + 1, i + 1 + H
        ok = (x < self.n) & (j >= 0)
        ret = np.full(len(ev), np.nan)
        exc = np.full(len(ev), np.nan)
        k = np.where(ok)[0]
        a0, a1 = self.A[e[k], j[k]], self.A[x[k], j[k]]
        r = a1 / a0 - 1 - COST
        mk = ev['市場'].values
        m = np.array([self.idx[mk[q]][x[q]] / self.idx[mk[q]][e[q]] - 1 for q in k])
        ret[k] = r
        exc[k] = r - m
        ew = np.full(len(ev), np.nan)
        ew[k] = r - self.ctrl(H)[i[k]]
        return ret, exc, ew

    def ctrl(self, H):
        """對照組：同一天所有出現在任何法人買超／賣超榜的個股，平均報酬（同樣 D+1 進場、扣成本）。"""
        key = ('ctrl', H)
        if key not in self.ew_cache:
            ev = self.rk[['i', '代號', '市場']].drop_duplicates(['i', '代號'])
            i = ev['i'].values
            j = ev['代號'].map(lambda c: self.col.get(c, -1)).values
            e, x = i + 1, i + 1 + H
            ok = (x < self.n) & (j >= 0)
            r = np.full(len(ev), np.nan)
            r[ok] = self.A[x[ok], j[ok]] / self.A[e[ok], j[ok]] - 1 - COST
            s = pd.Series(r).groupby(i).mean()
            out = np.full(self.n, np.nan)
            out[s.index.values] = s.values
            self.ew_cache[key] = out
        return self.ew_cache[key]

    def ew(self, H):
        if H not in self.ew_cache:
            A = self.A
            out = np.full(self.n, np.nan)
            for t in range(self.n - H):
                a0, a1 = A[t], A[t + H]
                ok = ~np.isnan(a0) & ~np.isnan(a1)
                if ok.sum() > 50:
                    out[t] = np.mean(a1[ok] / a0[ok] - 1)
            self.ew_cache[H] = out
        return self.ew_cache[H]


def nw_t(series, lag):
    """Newey-West t 值：處理持有期重疊造成的自我相關。series 為每日平均（沒有訊號的日子為 NaN，視為 0 筆）。"""
    x = series.dropna().values
    n = len(x)
    if n < 10:
        return np.nan
    u = x - x.mean()
    v = (u @ u) / n
    for L in range(1, min(lag, n - 1) + 1):
        w = 1 - L / (lag + 1)
        v += 2 * w * (u[L:] @ u[:-L]) / n
    return x.mean() / np.sqrt(v / n) if v > 0 else np.nan


def stats(P, ev, label, split=None):
    """回傳各持有期間的統計。split: 日期字串，切成前段（找規則）與後段（驗證）。"""
    rows = []
    ev = ev.drop_duplicates(['i', '代號'])
    for H in HS:
        ret, exc, ew = P.fwd(ev, H)
        d = pd.DataFrame({'i': ev['i'].values, 'ret': ret, 'exc': exc, 'ew': ew, 'date': [P.days[i] for i in ev['i'].values]}).dropna()
        parts = [('全期', d)]
        if split:
            parts += [('前段', d[d['date'] < split]), ('後段', d[d['date'] >= split])]
        for name, dd in parts:
            if len(dd) == 0:
                continue
            daily = dd.groupby('i')['ew'].mean().reindex(range(dd['i'].min(), dd['i'].max() + 1))
            rows.append({'訊號': label, '期間': name, '持有天數': H, '樣本數': len(dd), '訊號天數': int(daily.notna().sum()),
                         '平均報酬%': dd['ret'].mean() * 100, '平均超額(大盤)%': dd['exc'].mean() * 100,
                         '平均超額(對照)%': dd['ew'].mean() * 100, '超額(對照)中位數%': dd['ew'].median() * 100,
                         '勝率(贏對照)%': (dd['ew'] > 0).mean() * 100, '勝率(報酬>0)%': (dd['ret'] > 0).mean() * 100,
                         't值(NW)': nw_t(daily, H)})
    return rows


def events(P, mask=None, cols=('i', '代號', '市場')):
    rk = P.rk if mask is None else P.rk[mask]
    return rk[list(cols)].drop_duplicates(['i', '代號'])


def run(split=None):
    P = Panel()
    rk = P.rk
    out = []
    by_amt = rk['金額排名'].notna()

    # 基準：每天全部上榜個股（任何法人、任何方向）
    for inst in ['外資', '投信']:
        for side in ['買超', '賣超']:
            m = (rk['法人'] == inst) & (rk['方向'] == side) & by_amt
            out += stats(P, events(P, m), f'{inst}{side}（金額前20）', split)
            for lo, hi in [(1, 5), (6, 10), (11, 20)]:
                mm = m & rk['金額排名'].between(lo, hi)
                out += stats(P, events(P, mm), f'{inst}{side} 金額第{lo}-{hi}名', split)

    # 連續上榜
    for inst in ['外資', '投信']:
        for side in ['買超', '賣超']:
            st = P.streak(inst, side)
            m = (rk['法人'] == inst) & (rk['方向'] == side)
            ev = events(P, m).copy()
            ev['s'] = [st[(i, c)] for i, c in zip(ev['i'], ev['代號'])]
            for k, lab in [((1, 1), '第1天'), ((2, 2), '連2天'), ((3, 4), '連3-4天'), ((5, 999), '連5天以上')]:
                out += stats(P, ev[ev['s'].between(*k)], f'{inst}{side} {lab}', split)
            # 剛好第 3 天 / 第 5 天（只算一次，避免同一段連買重複計算）
            for k in [3, 5]:
                out += stats(P, ev[ev['s'] == k], f'{inst}{side} 剛滿連{k}天', split)

    # 土洋合作：同日外資、投信都在買超榜（或都在賣超榜）
    for side in ['買超', '賣超']:
        a, b = P.member[('外資', side)], P.member[('投信', side)]
        both = a & b
        ev = events(P)
        ev = ev[[(i, c) in both for i, c in zip(ev['i'], ev['代號'])]]
        out += stats(P, ev, f'土洋同步{side}', split)
    # 土洋對作：外資買、投信賣 / 外資賣、投信買
    for x, y, lab in [('買超', '賣超', '外資買、投信賣'), ('賣超', '買超', '外資賣、投信買')]:
        both = P.member[('外資', x)] & P.member[('投信', y)]
        ev = events(P)
        ev = ev[[(i, c) in both for i, c in zip(ev['i'], ev['代號'])]]
        out += stats(P, ev, lab, split)

    # 投信首買：今天在投信買超榜，過去 20 個交易日都不在投信買超榜
    tb = P.member[('投信', '買超')]
    ev = events(P, (rk['法人'] == '投信') & (rk['方向'] == '買超'))
    first = [all((i - k, c) not in tb for k in range(1, 21)) and i >= 20 for i, c in zip(ev['i'], ev['代號'])]
    out += stats(P, ev[first], '投信首買（20日內首次上榜）', split)

    # 由賣轉買：今天在買超榜，過去 5 天內曾在同法人賣超榜
    for inst in ['外資', '投信']:
        sb = P.member[(inst, '賣超')]
        ev = events(P, (rk['法人'] == inst) & (rk['方向'] == '買超'))
        flip = [any((i - k, c) in sb for k in range(1, 6)) for i, c in zip(ev['i'], ev['代號'])]
        out += stats(P, ev[flip], f'{inst}由賣轉買（5日內）', split)

    # 大盤環境：外資整體買超日 vs 賣超日，個股外資買超訊號
    fnet = P.mkt['外資淨'].values
    m = (rk['法人'] == '外資') & (rk['方向'] == '買超') & by_amt
    ev = events(P, m)
    out += stats(P, ev[fnet[ev['i'].values] > 0], '外資買超個股｜當天外資整體買超', split)
    out += stats(P, ev[fnet[ev['i'].values] < 0], '外資買超個股｜當天外資整體賣超', split)
    m = (rk['法人'] == '投信') & (rk['方向'] == '買超') & by_amt
    ev = events(P, m)
    out += stats(P, ev[fnet[ev['i'].values] > 0], '投信買超個股｜當天外資整體買超', split)
    out += stats(P, ev[fnet[ev['i'].values] < 0], '投信買超個股｜當天外資整體賣超', split)
    return pd.DataFrame(out)


if __name__ == '__main__':
    split = sys.argv[1] if len(sys.argv) > 1 else None
    df = run(split)
    pd.set_option('display.width', 250, 'display.max_rows', 500)
    df.to_csv(os.path.join(ROOT, 'research_result.csv'), index=False, encoding='utf-8-sig')
    show = df[df['持有天數'].isin([5, 20])][['訊號','期間','持有天數','樣本數','平均報酬%','平均超額(大盤)%','平均超額(對照)%','超額(對照)中位數%','勝率(贏對照)%','t值(NW)']].round(2)
    print(show.to_string(index=False))
