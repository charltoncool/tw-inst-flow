"""檢查網站資料是否為最新交易日。

結束代碼：
  0 = 資料是最新的；或交易所本身也還沒有資料（休市或尚未公布），不算失敗
  2 = 交易所已經有資料，但我們的資料還沒更新到（需要重抓）
結果會寫進 GitHub 的執行摘要（GITHUB_STEP_SUMMARY），方便在 Actions 頁面查看。
"""
import datetime as dt
import json
import os
import sys

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TZ = dt.timezone(dt.timedelta(hours=8))
READY = (16, 30)  # 上市、上櫃都公布後的時間


def expected_day(now):
    """現在應該要有資料的最新交易日（不含休市判斷）。"""
    d = now.date()
    if (now.hour, now.minute) < READY:
        d -= dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def exchange_has(d):
    """問證交所這天有沒有三大法人資料：True 有、False 沒有（休市或未公布）、None 連不上。"""
    ds = d.strftime('%Y%m%d')
    try:
        r = requests.get(f'https://www.twse.com.tw/rwd/zh/fund/T86?date={ds}&selectType=ALLBUT0999&response=json',
                         timeout=60, headers={'User-Agent': 'Mozilla/5.0'})
        j = r.json()
        return j.get('stat') == 'OK' and bool(j.get('data'))
    except Exception:  # noqa: BLE001
        return None


def main():
    now = dt.datetime.now(TZ)
    exp = expected_day(now)
    exp_s = exp.strftime('%Y-%m-%d')
    info = json.load(open(os.path.join(ROOT, 'data', 'updated.json'), encoding='utf-8'))
    last = info['last_date']
    lines = [f'### 資料檢查（{now:%Y-%m-%d %H:%M} 台灣時間）', f'- 應有的最新交易日：{exp_s}', f'- 網站資料最新日期：{last}']
    code = 0
    if last >= exp_s:
        top = pd.read_csv(os.path.join(ROOT, 'data', f'top20_{last[:4]}.csv'), usecols=['日期', '市場', '法人'], dtype=str)
        t = top[top['日期'] == last]
        cnt = t.groupby(['市場', '法人']).size().to_dict()
        ok = all(cnt.get((m, i), 0) > 0 for m in ('上市', '上櫃') for i in ('外資', '投信'))
        lines.append(f'- {last} 筆數：' + '、'.join(f'{m}{i} {n}' for (m, i), n in sorted(cnt.items())))
        if ok:
            lines.append('- ✅ 資料是最新的，上市、上櫃的外資與投信都有')
        else:
            lines.append('- ❌ 最新一天的資料不完整（缺上市或上櫃），需要重抓')
            code = 2
    else:
        has = exchange_has(exp)
        if has is False:
            lines.append(f'- ⏸ 證交所也還沒有 {exp_s} 的資料（休市或尚未公布），不算失敗')
        elif has is None:
            lines.append('- ⚠️ 連不上證交所，無法判斷；視為需要重抓')
            code = 2
        else:
            lines.append(f'- ❌ 證交所已經有 {exp_s} 的資料，但網站還沒更新到，需要重抓')
            code = 2
    text = '\n'.join(lines)
    print(text)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as f:
            f.write(text + '\n\n')
    sys.exit(code)


if __name__ == '__main__':
    main()
