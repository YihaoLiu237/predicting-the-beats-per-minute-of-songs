"""Generate a standalone Chinese HTML report and a CSV with bin statistics."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, spearmanr

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' if (ROOT / 'data').is_dir() else ROOT
OUT = ROOT / 'eda'


def load(name):
    path = DATA / name
    with path.open() as f:
        names = next(csv.reader(f))
    values = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    if not np.isfinite(values).all():
        raise ValueError(f'{name} 含非有限值')
    return names, values


def chart(series, labels, low, high, unit=''):
    # Use a common vertical scale for all feature profiles.
    width = 800 / len(labels)
    svg = ['<svg viewBox="0 0 900 225" role="img">']
    for i in range(5):
        y = 180 - i * 40
        tick = low + i * (high-low) / 4
        svg.append(f'<path d="M65 {y}h800" stroke="#dbe4eb"/><text x="58" y="{y+4}" text-anchor="end">{tick:.2f}{unit}</text>')
    for j, (values, color) in enumerate(zip(series, ['#087e83', '#d27424'])):
        for i, v in enumerate(values):
            h = (v-low)*160/(high-low)
            x = 65 + width*(i+.08+j*.42)
            w = width*.84/len(series)
            svg.append(f'<rect x="{x}" y="{180-h}" width="{w}" height="{h}" fill="{color}"><title>{labels[i]} · {v:.4f}{unit}</title></rect>')
    for i, label in enumerate(labels):
        if len(labels) <= 12 or i % 3 == 0:
            svg.append(f'<text x="{65+width*(i+.5)}" y="203" text-anchor="middle">{label}</text>')
    return ''.join(svg) + '</svg>'


def main():
    names, train = load('train.csv')
    test_names, test = load('test.csv')
    if names != test_names + ['BeatsPerMinute'] or names[0] != 'id':
        raise ValueError('Unexpected columns')
    OUT.mkdir(exist_ok=True)
    X, y, T = train[:, 1:-1], train[:, -1], test[:, 1:]
    unique, group, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    lo, hi = np.full(len(unique), np.inf), np.full(len(unique), -np.inf)
    np.minimum.at(lo, group, y)
    np.maximum.at(hi, group, y)
    q = np.percentile(y, [0, 25, 50, 75, 100])
    margin = 1.5*(q[3]-q[1])
    outliers = np.sum((y < q[1]-margin) | (y > q[3]+margin))
    edges = np.arange(np.floor(q[0]/5)*5, np.floor(q[-1]/5)*5+6, 5)
    hist = np.histogram(y, edges)[0]*100/len(y)
    peak = edges[hist.argmax()]
    intro = f"""训练集 {len(X):,} 行，测试集 {len(T):,} 行，所有数值均有限。BPM 均值 {y.mean():.3f}，标准差 {y.std():.3f}。
    最小值、下四分位数、中位数、上四分位数和最大值依次为 {' / '.join(f'{v:.2f}' for v in q)}。
    每 5 BPM 一组，[{peak:g}, {peak+5:g}) 占比最高（{hist.max():.2f}%）。按 1.5 倍四分位距规则标记 {outliers:,} 行，仅作提示，未删除。
    排除 ID 后，九项特征完全相同的重复组有 {sum(counts>1):,} 个，涉及 {counts[counts>1].sum():,} 行，其中 {sum(lo!=hi):,} 个组对应多个 BPM。"""
    print(intro)
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>歌曲 BPM 探索报告</title>
    <style>body{max-width:960px;margin:4% auto;padding:0 3%;font:16px/1.8 system-ui;color:#183047;background:#f2f6f9}
    section{background:white;border-radius:14px;padding:3%;margin:20px 0;overflow:auto}
    h1,h2,h3{line-height:1.3}svg{width:100%;min-width:540px;font:13px system-ui;fill:#425365}
    table{width:100%;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
    td,th{padding:6px;border-bottom:1px solid #eee}td:first-child,th:first-child{text-align:left}
    b{color:#087e83}em{color:#b5580d;font-style:normal}</style>
    <h1>歌曲 BPM 探索报告</h1><section><h2>节奏分布与重复样本</h2>''', intro,
            '<p>横轴为 BPM 区间下界，纵轴为训练样本占比。</p>',
            chart([hist], edges[:-1].astype(int), 0, np.ceil(hist.max()), '%'), '</section>']
    rows, profiles, details = [], [], []
    for name, x, t in zip(names[1:-1], X.T, T.T):
        cuts = np.unique(np.quantile(x, np.arange(1,10)/10))
        cuts = cuts[cuts > x.min()]
        a, b = [np.searchsorted(cuts, z, side='right') for z in (x,t)]
        n = len(cuts)+1
        ca, cb = [np.bincount(z, minlength=n) for z in (a,b)]
        means = np.bincount(a, weights=y, minlength=n)/ca
        r = np.corrcoef(x,y)[0,1]
        rho = spearmanr(x,y).statistic
        ks = ks_2samp(x,t,method='asymp').statistic
        rows.append((name,r,rho,np.ptp(means),ks,x.mean(),t.mean()))
        profiles.append((name,means,ca*100/len(x),cb*100/len(t)))
        bounds = [-np.inf,*cuts,np.inf]
        for i in range(n):
            details.append([name,i+1,*bounds[i:i+2],ca[i],cb[i],means[i]])
    with (OUT/'bins.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['feature','bin','lower_inclusive','upper_exclusive','train_n','test_n','mean_bpm'])
        writer.writerows(details)
    rows.sort(key=lambda row:-row[3])
    first = rows[0]
    shift = max(rows,key=lambda row:row[4])
    summary = (f'分箱均值极差最大的是 {first[0]}（{first[3]:.3f} BPM）。'
               f'训练与测试的累计分布最大差异出现在 {shift[0]}（{shift[4]*100:.3f} 个百分点）。')
    print(summary)
    html.append(f'<section><h2>单特征关系与分布差异</h2>{summary}<p>Pearson 衡量线性关系，Spearman 衡量秩相关。KS 为两组经验累计分布的最大绝对差。极差按各箱平均 BPM 计算，不能直接代表验证集收益。</p><table><tr><th>特征<th>Pearson<th>Spearman<th>极差 BPM<th>KS<th>训练均值<th>测试均值</tr>')
    for name,*values in rows:
        print(name, *(round(v,5) for v in values[:4]))
        html.append(f'<tr><td>{name}'+''.join(f'<td>{v:.5f}' for v in values)+'</tr>')
    html.append('</table></section><h2>各特征从低到高分箱</h2>按训练集十分位数切分，测试集沿用相同边界。相同值归入同一箱，重复边界合并。第一张图纵轴从局部下限起，便于查看微小差异。悬停可查看数值。')
    low = np.floor(min(p[1].min() for p in profiles))
    high = np.ceil(max(p[1].max() for p in profiles))
    top = np.ceil(max(max(a.max(),b.max()) for _,_,a,b in profiles))
    for name,means,a,b in profiles:
        labels = list(range(1,len(a)+1))
        html.extend([f'<section><h3>{name}</h3>训练集平均 BPM',chart([means],labels,low,high),
                     '<b>训练集占比</b>　<em>测试集占比</em>',chart([a,b],labels,0,top,'%'),'</section>'])
        if name == first[0]:
            print(means)
    (OUT/'report.html').write_text(''.join(html)+'</html>',encoding='utf-8')


if __name__ == '__main__':
    main()
