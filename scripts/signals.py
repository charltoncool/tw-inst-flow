"""每日訊號清單：依三年回測挑出的訊號，標出每天符合條件的個股，並記錄每次訊號之後的實際表現。

輸出：
- data/signals.csv：每一次訊號（日期、訊號、個股、當天籌碼、之後 5／20 日報酬與超額報酬）
- data/signal_stats.json：每個訊號的歷史回測統計（2024–2025 找規則、2026 起驗證）

報酬計算與 research.py 相同：D+1 收盤進場、扣交易成本、還原報酬；
超額報酬的對照組是「同一天所有出現在任何法人榜上的個股」。
"""
import json
import os

import numpy as np
import pandas as pd

import research as R

ROOT = R.ROOT
OUT = os.path.join(ROOT, 'data')
SPLIT = '20260101'

SIGNALS = [
    {'id': 'f34', 'name': '外資連買 3–4 天', 'kind': 'good', 'hold': '5–20 個交易日',
     'desc': '外資連續第 3 或第 4 天出現在買超前 20 名榜上。短線（5 天）和波段（20 天）都有效，是唯一短線也有用的訊號。',
     'research': '外資買超 連3-4天'},
    {'id': 'fbts', 'name': '外資買超、投信賣超', 'kind': 'good', 'hold': '10–20 個交易日',
     'desc': '同一天外資在買超榜、投信在賣超榜。投信調節、外資承接的股票，之後表現較好。',
     'research': '外資買、投信賣'},
    {'id': 'both', 'name': '土洋同步買超', 'kind': 'watch', 'hold': '20 個交易日',
     'desc': '同一天外資、投信都在買超前 20 名榜上。前兩年很強，2026 年方向一致但統計還不夠強。',
     'research': '土洋同步買超'},
    {'id': 'sboth', 'name': '土洋同步賣超', 'kind': 'info', 'hold': '—',
     'desc': '同一天外資、投信都在賣超前 20 名榜上。三年回測顯示之後的表現跟對照組差不多，沒有明顯的下跌預測力，所以只列出參考，不要單憑它就賣出。',
     'research': '土洋同步賣超'},
    {'id': 'f610', 'name': '外資買超金額第 6–10 名', 'kind': 'watch', 'hold': '20 個交易日',
     'desc': '外資買超金額（股數×收盤價）排在第 6–10 名。比第 1–5 名更穩，但 2026 年統計還不夠強。',
     'research': '外資買超 金額第6-10名'},
    {'id': 'tfirst', 'name': '投信首次上買超榜', 'kind': 'avoid', 'hold': '20 個交易日',
     'desc': '投信今天上買超榜，但過去 20 個交易日都沒上過。兩段回測都落後對照組，宜避開或不追。',
     'research': '投信首買（20日內首次上榜）'},
    {'id': 'fs5', 'name': '外資連賣 5 天以上', 'kind': 'avoid', 'hold': '5–20 個交易日',
     'desc': '外資連續 5 天以上出現在賣超前 20 名榜上。之後普遍落後對照組，宜避開。',
     'research': '外資賣超 連5天以上'},
]


def events_for(P):
    rk = P.rk
    base = rk[['i', '代號', '市場', '名稱']].drop_duplicates(['i', '代號'])
    key = list(zip(base['i'], base['代號']))
    fb, fs, tb, ts = (P.member[(a, b)] for a, b in [('外資', '買超'), ('外資', '賣超'), ('投信', '買超'), ('投信', '賣超')])
    st_fb, st_fs = P.streak('外資', '買超'), P.streak('外資', '賣超')
    amt = rk[(rk['法人'] == '外資') & (rk['方向'] == '買超')].set_index(['i', '代號'])['金額排名']
    out = {}
    out['f34'] = [k in fb and 3 <= st_fb[k] <= 4 for k in key]
    out['fbts'] = [k in fb and k in ts for k in key]
    out['both'] = [k in fb and k in tb for k in key]
    out['sboth'] = [k in fs and k in ts for k in key]
    out['f610'] = [k in fb and 6 <= (amt.get(k) if not pd.isna(amt.get(k, np.nan)) else 0) <= 10 for k in key]
    out['tfirst'] = [k in tb and k[0] >= 20 and all((k[0] - d, k[1]) not in tb for d in range(1, 21)) for k in key]
    out['fs5'] = [k in fs and st_fs[k] >= 5 for k in key]
    return base, out, st_fb, st_fs


def main():
    P = R.Panel()
    base, masks, st_fb, st_fs = events_for(P)
    rk = P.rk
    lots = rk.set_index(['i', '代號', '法人'])['買賣超股數']
    rows, stats = [], {}
    for sg in SIGNALS:
        ev = base[np.array(masks[sg['id']])].copy()
        # 回測統計（與 research.py 相同口徑）
        st = pd.DataFrame(R.stats(P, ev, sg['name'], SPLIT))
        stats[sg['id']] = {k: sg[k] for k in ('name', 'kind', 'hold', 'desc')}
        for part, lab in [('前段', 'train'), ('後段', 'test'), ('全期', 'all')]:
            stats[sg['id']][lab] = {str(int(r['持有天數'])): {'ret': round(r['平均報酬%'], 2), 'exc': round(r['平均超額(對照)%'], 2),
                                                          'win': round(r['勝率(贏對照)%'], 1), 'n': int(r['樣本數']),
                                                          't': None if pd.isna(r['t值(NW)']) else round(r['t值(NW)'], 2)}
                                    for _, r in st[st['期間'] == part].iterrows()}
        # 每一次訊號的明細與之後表現
        rec = {}
        for H in (5, 20):
            ret, _, exc = P.fwd(ev, H)
            rec[H] = (ret, exc)
        for q, (i, c, mk, nm) in enumerate(zip(ev['i'], ev['代號'], ev['市場'], ev['名稱'])):
            f = lots.get((i, c, '外資'), np.nan)
            t = lots.get((i, c, '投信'), np.nan)
            rows.append({'日期': f"{P.days[i][:4]}-{P.days[i][4:6]}-{P.days[i][6:]}", '訊號': sg['id'], '代號': c, '名稱': nm, '市場': mk,
                         '外資張數': None if pd.isna(f) else round(f / 1000), '投信張數': None if pd.isna(t) else round(t / 1000),
                         '外資連買': st_fb.get((i, c), 0), '外資連賣': st_fs.get((i, c), 0),
                         'T5報酬%': rec[5][0][q] * 100, 'T5超額%': rec[5][1][q] * 100, 'T20報酬%': rec[20][0][q] * 100, 'T20超額%': rec[20][1][q] * 100})
    df = pd.DataFrame(rows)
    for c in ['T5報酬%', 'T5超額%', 'T20報酬%', 'T20超額%']:
        df[c] = df[c].round(2)
    for c in ['外資張數', '投信張數']:
        df[c] = df[c].astype('Int64')
    df.sort_values(['日期', '訊號', '代號']).to_csv(os.path.join(OUT, 'signals.csv'), index=False)
    meta = {'split': '2024–2025 找規則、2026 起驗證', 'cost': round(R.COST * 100, 2), 'order': [s['id'] for s in SIGNALS], 'signals': stats}
    with open(os.path.join(OUT, 'signal_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print('signals', len(df), df.groupby('訊號').size().to_dict())


if __name__ == '__main__':
    main()
