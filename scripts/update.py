"""台股外資／投信 每日買賣超前 20 名：抓取新資料並重建網頁用資料。

GitHub Actions 每個交易日執行一次（見 .github/workflows/daily.yml）。
1. 補抓最近 14 天內還沒有的交易日（證交所、櫃買中心公開接口）
2. 把原始資料接在 data/raw/ 後面
3. 重算上榜後 1/3/5/10/20 日報酬，輸出網頁讀的 data/*.csv
"""
import datetime as dt
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'data')
F_TOP = os.path.join(RAW, 'top20_all.csv')
F_MKT = os.path.join(RAW, 'market_all.csv')
F_PX = os.path.join(RAW, 'px.csv')
F_HOL = os.path.join(RAW, 'holidays.txt')
TZ = dt.timezone(dt.timedelta(hours=8))
CODE = re.compile(r'^[1-9]\d{3}$')  # 只收 4 碼個股，排除 ETF／ETN／DR
NS = [1, 3, 5, 10, 20]

TOP_COLS = ['日期', '市場', '法人', '方向', '張數排名', '金額排名', '代號', '名稱', '買賣超股數', '收盤價', '漲跌']
MKT_COLS = ['日期', '加權指數', '加權漲跌點', '上市成交金額元', '上市外資元', '上市投信元', '上市自營商元', '上市三大法人元',
            '櫃買指數', '櫃買漲跌點', '上櫃成交金額元', '上櫃外資元', '上櫃投信元', '上櫃自營商元', '上櫃三大法人元']

S = requests.Session()
S.headers['User-Agent'] = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36'


def log(msg):
    print(f"{dt.datetime.now(TZ):%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def get(url):
    for i in range(4):
        try:
            r = S.get(url, timeout=60)
            r.raise_for_status()
            time.sleep(3)  # 放慢速度，避免被暫時封鎖
            return r.json()
        except Exception as e:  # noqa: BLE001
            log(f'  連線失敗（第 {i + 1} 次），稍後重試：{e}')
            time.sleep(15 * (i + 1))
    return None


def num(s):
    if s is None:
        return None
    try:
        return float(str(s).replace(',', '').replace('+', '').strip())
    except ValueError:
        return None


def top20(recs, ds, mk):
    """依張數與金額（股數×收盤價）排出外資、投信的買超／賣超前 20 名。"""
    rows = []
    for lab, k in (('外資', 'f'), ('投信', 't')):
        keep = {}
        amt = lambda x: x[k] * (x['close'] or 0)  # noqa: E731
        pos = [x for x in recs if x[k] > 0]
        neg = [x for x in recs if x[k] < 0]
        lists = [('買超', 'rs', sorted(pos, key=lambda x: -x[k])[:20]), ('賣超', 'rs', sorted(neg, key=lambda x: x[k])[:20]),
                 ('買超', 'ra', sorted(pos, key=lambda x: -amt(x))[:20]), ('賣超', 'ra', sorted(neg, key=lambda x: amt(x))[:20])]
        for side, key, lst in lists:
            for i, x in enumerate(lst, 1):
                keep.setdefault(x['code'] + side, {'x': x, 'side': side, 'rs': None, 'ra': None})[key] = i
        for v in keep.values():
            x = v['x']
            rows.append([ds, mk, lab, v['side'], v['rs'], v['ra'], x['code'], x['name'], x[k], x['close'], x['chg']])
    return rows


def twse(d):
    ds = d.strftime('%Y%m%d')
    t = get(f'https://www.twse.com.tw/rwd/zh/fund/T86?date={ds}&selectType=ALLBUT0999&response=json')
    if t is None:
        raise RuntimeError('證交所三大法人資料抓不到')
    if t.get('stat') != 'OK' or not t.get('data'):
        return None  # 休市或尚未公布
    m = get(f'https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={ds}&type=ALLBUT0999&response=json')
    b = get(f'https://www.twse.com.tw/rwd/zh/fund/BFI82U?type=day&dayDate={ds}&response=json')
    if not m or not m.get('tables') or not b or not b.get('data'):
        raise RuntimeError('證交所行情或法人金額抓不到')
    tb = next(x for x in m['tables'] if x.get('fields') and x['fields'][0] == '證券代號' and '收盤價' in x['fields'])
    ic, isg, idf = tb['fields'].index('收盤價'), tb['fields'].index('漲跌(+/-)'), tb['fields'].index('漲跌價差')
    px, closes = {}, []
    for r in tb['data']:
        c = r[0].strip()
        if not CODE.match(c):
            continue
        cl = num(r[ic])
        if not cl:
            continue
        ch = (-1 if '-' in str(r[isg]) else 1) * (num(r[idf]) or 0)
        px[c] = (cl, ch)
        closes.append([ds, '上市', c, cl, ch])
    recs = []
    for r in t['data']:
        c = r[0].strip()
        if CODE.match(c):
            cl, ch = px.get(c, (None, None))
            recs.append({'code': c, 'name': r[1].strip(), 'f': (num(r[4]) or 0) + (num(r[7]) or 0), 't': num(r[10]) or 0, 'close': cl, 'chg': ch})
    ir = next(r for r in m['tables'][0]['data'] if r[0] == '發行量加權股價指數')
    st = next((x for x in m['tables'] if '大盤統計資訊' in (x.get('title') or '')), None)
    tot = next((r for r in st['data'] if str(r[0]).startswith('總計')), None) if st else None
    bf = {r[0].strip(): num(r[3]) for r in b['data']}
    mkt = [num(ir[1]), (-1 if '-' in str(ir[2]) else 1) * num(ir[3]), num(tot[1]) if tot else None,
           (bf.get('外資及陸資(不含外資自營商)') or 0) + (bf.get('外資自營商') or 0), bf.get('投信'),
           (bf.get('自營商(自行買賣)') or 0) + (bf.get('自營商(避險)') or 0), bf.get('合計')]
    return top20(recs, ds, '上市'), closes, mkt


def tpex(d):
    ds = d.strftime('%Y%m%d')
    roc = f'{d.year - 1911}/{d:%m/%d}'
    t = get(f'https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php?l=zh-tw&o=json&se=EW&t=D&d={roc}')
    if t is None:
        raise RuntimeError('櫃買中心三大法人資料抓不到')
    tb = (t.get('tables') or [None])[0]
    if not tb or not tb.get('data') or tb.get('date') != roc:
        return None
    q = get(f'https://www.tpex.org.tw/web/stock/aftertrading/otc_quotes_no1430/stk_wn1430_result.php?l=zh-tw&o=json&se=EW&d={roc}')
    s = get(f'https://www.tpex.org.tw/web/stock/3insti/3insti_summary/3itrdsum_result.php?l=zh-tw&o=json&t=D&p=0&d={roc}')
    ix = get(f'https://www.tpex.org.tw/web/stock/aftertrading/daily_trading_index/st41_result.php?l=zh-tw&o=json&d={d.year - 1911}/{d:%m}/01')
    if not q or not s:
        raise RuntimeError('櫃買中心行情或法人金額抓不到')
    px, closes = {}, []
    for r in q['tables'][0]['data']:
        c = r[0].strip()
        if not CODE.match(c):
            continue
        cl = num(r[2])
        if not cl:
            continue
        ch = num(r[3]) or 0
        px[c] = (cl, ch)
        closes.append([ds, '上櫃', c, cl, ch])
    recs = []
    for r in tb['data']:
        c = r[0].strip()
        if CODE.match(c):
            cl, ch = px.get(c, (None, None))
            recs.append({'code': c, 'name': r[1].strip(), 'f': num(r[10]) or 0, 't': num(r[13]) or 0, 'close': cl, 'chg': ch})
    bf = {r[0].strip(): num(r[3]) for r in s['tables'][0]['data']}
    irow = next((r for r in (ix or {}).get('tables', [{}])[0].get('data', []) if r[0] == roc), None)
    mkt = [num(irow[4]) if irow else None, num(irow[5]) if irow else None, num(irow[2]) * 1000 if irow else None,
           bf.get('外資及陸資合計'), bf.get('投信'), bf.get('自營商合計'), bf.get('三大法人合計*')]
    return top20(recs, ds, '上櫃'), closes, mkt


def fetch_missing(back_days=14):
    top = pd.read_csv(F_TOP, dtype=str, keep_default_na=False)
    mkt = pd.read_csv(F_MKT, dtype={'日期': str})
    px = pd.read_csv(F_PX, dtype={'date': str, 'code': str})
    done = set(top['日期'])
    hol = set(open(F_HOL, encoding='utf-8').read().split()) if os.path.exists(F_HOL) else set()
    now = dt.datetime.now(TZ)
    added = 0
    for i in range(back_days, -1, -1):
        d = (now - dt.timedelta(days=i)).date()
        ds = d.strftime('%Y%m%d')
        if d.weekday() >= 5 or ds in done or ds in hol:
            continue
        if i == 0 and now.hour * 60 + now.minute < 16 * 60 + 30:
            log('今天 16:30 前資料可能還沒公布，先跳過')
            continue
        try:
            log(f'{ds} 抓取中…')
            tw = twse(d)
            if tw is None:
                if i > 0:
                    with open(F_HOL, 'a', encoding='utf-8') as f:
                        f.write(ds + '\n')
                    log(f'{ds} 休市')
                else:
                    log(f'{ds} 證交所尚無資料（休市或還沒公布）')
                continue
            tp = tpex(d)
            if tp is None:
                raise RuntimeError('櫃買中心尚無這天的資料，下次執行會再補抓')
            new_top = pd.DataFrame(tw[0] + tp[0], columns=TOP_COLS)
            new_px = pd.DataFrame(tw[1] + tp[1], columns=['date', 'market', 'code', 'close', 'chg'])
            top = pd.concat([top, new_top.astype(object).where(new_top.notna(), '').astype(str)], ignore_index=True)
            px = pd.concat([px, new_px], ignore_index=True)
            mkt = pd.concat([mkt, pd.DataFrame([[ds] + tw[2] + tp[2]], columns=MKT_COLS)], ignore_index=True)
            done.add(ds)
            added += 1
            log(f'{ds} 完成：前 20 名 {len(new_top)} 筆')
        except Exception as e:  # noqa: BLE001
            log(f'{ds} 失敗：{e}')
    if added:
        save_raw(top, mkt, px)
    return added


def save_raw(top, mkt, px):
    top.sort_values('日期', kind='stable').to_csv(F_TOP, index=False, encoding='utf-8-sig')
    mkt.drop_duplicates('日期', keep='last').sort_values('日期').to_csv(F_MKT, index=False, encoding='utf-8-sig')
    px.drop_duplicates(['date', 'code'], keep='last').sort_values(['date', 'market', 'code']).to_csv(F_PX, index=False)


def backfill(start, end, prices_only_until=None):
    """補抓 start～end（YYYYMMDD）的完整資料；prices_only_until 之前已有的日子只補收盤價。"""
    top = pd.read_csv(F_TOP, dtype=str, keep_default_na=False)
    mkt = pd.read_csv(F_MKT, dtype={'日期': str})
    px = pd.read_csv(F_PX, dtype={'date': str, 'code': str})
    done = set(top['日期'])
    hol = set(open(F_HOL, encoding='utf-8').read().split()) if os.path.exists(F_HOL) else set()
    d = dt.datetime.strptime(start, '%Y%m%d').date()
    d_end = dt.datetime.strptime(end, '%Y%m%d').date()
    added = since_save = fails = 0
    while d <= d_end:
        ds = d.strftime('%Y%m%d')
        d += dt.timedelta(days=1)
        if dt.datetime.strptime(ds, '%Y%m%d').weekday() >= 5 or ds in hol:
            continue
        if ds in done:
            if prices_only_until and ds <= prices_only_until:
                try:
                    tw = twse(dt.datetime.strptime(ds, '%Y%m%d').date())
                    tp = tpex(dt.datetime.strptime(ds, '%Y%m%d').date())
                    if tw and tp:
                        px = pd.concat([px, pd.DataFrame(tw[1] + tp[1], columns=['date', 'market', 'code', 'close', 'chg'])], ignore_index=True)
                        log(f'{ds} 補收盤價完成')
                        since_save += 1
                except Exception as e:  # noqa: BLE001
                    log(f'{ds} 補收盤價失敗：{e}')
            continue
        try:
            day = dt.datetime.strptime(ds, '%Y%m%d').date()
            tw = twse(day)
            if tw is None:
                with open(F_HOL, 'a', encoding='utf-8') as f:
                    f.write(ds + '\n')
                log(f'{ds} 休市')
                continue
            tp = tpex(day)
            if tp is None:
                raise RuntimeError('櫃買中心沒有這天的資料')
            new_top = pd.DataFrame(tw[0] + tp[0], columns=TOP_COLS)
            top = pd.concat([top, new_top.astype(object).where(new_top.notna(), '').astype(str)], ignore_index=True)
            px = pd.concat([px, pd.DataFrame(tw[1] + tp[1], columns=['date', 'market', 'code', 'close', 'chg'])], ignore_index=True)
            mkt = pd.concat([mkt, pd.DataFrame([[ds] + tw[2] + tp[2]], columns=MKT_COLS)], ignore_index=True)
            done.add(ds)
            added += 1
            since_save += 1
            fails = 0
            log(f'{ds} 完成：前 20 名 {len(new_top)} 筆')
        except Exception as e:  # noqa: BLE001
            fails += 1
            log(f'{ds} 失敗：{e}')
            if fails >= 8:
                log('連續失敗太多次，先停止（可能被暫時封鎖），已抓到的資料會保存')
                break
        if since_save >= 20:
            save_raw(top, mkt, px)
            since_save = 0
    save_raw(top, mkt, px)
    return added


def fmt_int_rank(s):
    v = pd.to_numeric(s, errors='coerce')
    return v.astype('Int64')


def rebuild():
    rk = pd.read_csv(F_TOP, dtype=str, keep_default_na=False)
    mkt = pd.read_csv(F_MKT, dtype={'日期': str}).sort_values('日期').reset_index(drop=True)
    px = pd.read_csv(F_PX, dtype={'date': str, 'code': str}).drop_duplicates(['date', 'code'], keep='last')
    days = list(mkt['日期'])
    pos = {d: i for i, d in enumerate(days)}
    rk = rk[rk['日期'].isin(pos)].copy()
    for c in ['買賣超股數', '收盤價', '漲跌']:
        rk[c] = pd.to_numeric(rk[c], errors='coerce')

    # 還原報酬指數：日報酬 = 漲跌 / 前一日參考價（除權息不算成下跌）
    px['r'] = px['chg'] / (px['close'] - px['chg'])
    cl = px.pivot(index='date', columns='code', values='close').reindex(days)
    rr = px.pivot(index='date', columns='code', values='r').reindex(days).fillna(0)
    adj = (1 + rr).cumprod().where(cl.ffill().notna())
    A = adj.values
    col = {c: j for j, c in enumerate(adj.columns)}
    idx = {'上市': mkt['加權指數'].values.astype(float), '上櫃': mkt['櫃買指數'].values.astype(float)}

    ii = rk['日期'].map(pos).values
    jj = rk['代號'].map(lambda c: col.get(c, -1)).values
    out = pd.DataFrame({
        '日期': pd.to_datetime(rk['日期'], format='%Y%m%d').dt.strftime('%Y-%m-%d').values,
        '市場': rk['市場'].values, '法人': rk['法人'].values, '方向': rk['方向'].values,
        '張數排名': fmt_int_rank(rk['張數排名']).values, '金額排名': fmt_int_rank(rk['金額排名']).values,
        '代號': rk['代號'].values, '名稱': rk['名稱'].values,
        '買賣超張數': (rk['買賣超股數'] / 1000).round(0).astype('Int64').values,
        '收盤價': rk['收盤價'].values,
        '估算金額億': (rk['買賣超股數'] * rk['收盤價'] / 1e8).round(2).values,
        '當日漲跌%': (rk['漲跌'] / (rk['收盤價'] - rk['漲跌']) * 100).round(2).values,
    })
    mk = rk['市場'].values
    n_days = len(days)
    for n in NS:
        s = np.full(len(rk), np.nan)
        x = np.full(len(rk), np.nan)
        ok = (ii + n < n_days) & (jj >= 0)
        k = np.where(ok)[0]
        a0 = A[ii[k], jj[k]]
        a1 = A[ii[k] + n, jj[k]]
        sv = a1 / a0 - 1
        mv = np.array([idx[mk[q]][ii[q] + n] / idx[mk[q]][ii[q]] - 1 for q in k])
        s[k] = sv
        x[k] = sv - mv
        out[f'T{n}個股%'] = np.round(s * 100, 2)
        out[f'T{n}超額%'] = np.round(x * 100, 2)
    out = out.sort_values(['日期', '市場', '法人', '方向', '張數排名', '金額排名'], na_position='last')
    # 依年份拆檔，網頁只載入需要的年份（手機比較快）
    years = sorted(out['日期'].str[:4].unique())
    for y in years:
        out[out['日期'].str.startswith(y)].to_csv(os.path.join(OUT, f'top20_{y}.csv'), index=False)
    old = os.path.join(OUT, 'top20.csv')
    if os.path.exists(old):
        os.remove(old)

    E8 = 1e8
    m = pd.DataFrame({'日期': pd.to_datetime(mkt['日期'], format='%Y%m%d').dt.strftime('%Y-%m-%d')})
    m['加權指數'] = mkt['加權指數'].round(2)
    m['加權漲跌點'] = mkt['加權漲跌點'].round(2)
    m['加權漲跌'] = (mkt['加權漲跌點'] / (mkt['加權指數'] - mkt['加權漲跌點'])).round(4)
    m['上市成交億'] = (mkt['上市成交金額元'] / E8).round(2)
    for a, b in [('上市外資億', '上市外資元'), ('上市投信億', '上市投信元'), ('上市自營億', '上市自營商元'), ('上市三大法人億', '上市三大法人元')]:
        m[a] = (mkt[b] / E8).round(2)
    m['櫃買指數'] = mkt['櫃買指數'].round(2)
    m['櫃買漲跌點'] = mkt['櫃買漲跌點'].round(2)
    m['櫃買漲跌'] = (mkt['櫃買漲跌點'] / (mkt['櫃買指數'] - mkt['櫃買漲跌點'])).round(4)
    m['上櫃成交億'] = (mkt['上櫃成交金額元'] / E8).round(2)
    for a, b in [('上櫃外資億', '上櫃外資元'), ('上櫃投信億', '上櫃投信元'), ('上櫃自營億', '上櫃自營商元'), ('上櫃三大法人億', '上櫃三大法人元')]:
        m[a] = (mkt[b] / E8).round(2)
    m.to_csv(os.path.join(OUT, 'market.csv'), index=False)

    last = rk.sort_values('日期').drop_duplicates('代號', keep='last')
    order = sorted(set(rk['代號']) & set(cl.columns), key=lambda c: (0 if last.set_index('代號').loc[c, '市場'] == '上市' else 1, c))
    w = cl[order].copy()
    w.index = pd.to_datetime(w.index, format='%Y%m%d').strftime('%Y-%m-%d')
    w.index.name = '日期'
    w.to_csv(os.path.join(OUT, 'prices.csv'))
    last[['代號', '名稱', '市場']].sort_values(['市場', '代號'], ascending=[False, True]).to_csv(os.path.join(OUT, 'stocks.csv'), index=False)

    info = {'years': years, 'first_date': m['日期'].iloc[0], 'last_date': m['日期'].iloc[-1], 'updated_at': dt.datetime.now(TZ).isoformat(timespec='seconds'), 'days': len(days), 'rows': len(out)}
    with open(os.path.join(OUT, 'updated.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False)
    log(f'重建完成：{info}')
    import signals  # 每日訊號清單（scripts/signals.py）
    signals.main()


if __name__ == '__main__':
    n = 0
    if '--backfill' in sys.argv:
        a = [x for x in sys.argv[sys.argv.index('--backfill') + 1:] if not x.startswith('--')]
        n = backfill(a[0], a[1], a[2] if len(a) > 2 else None)
        log(f'補資料新增 {n} 個交易日')
        if '--no-rebuild' not in sys.argv:
            rebuild()
        sys.exit(0)
    if '--rebuild-only' not in sys.argv:
        n = fetch_missing()
        log(f'本次新增 {n} 個交易日')
    if n or '--rebuild-only' in sys.argv or not os.path.exists(os.path.join(OUT, 'updated.json')):
        rebuild()
