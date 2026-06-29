import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ========================== 配置 ==========================
BASE = Path(__file__).parent if '__file__' in dir() else Path.cwd()
OUTPUT = BASE / 'output_3'
OUTPUT.mkdir(exist_ok=True)
sns.set_style("whitegrid")

import matplotlib.font_manager as fm
font_names_set = [f.name for f in fm.fontManager.ttflist]
for fn in ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong', 'Noto Sans SC']:
    if fn in font_names_set:
        plt.rcParams['font.sans-serif'] = [fn, 'DejaVu Sans']
        plt.rcParams['font.family'] = 'sans-serif'
        print(f"[字体] {fn}")
        break
plt.rcParams['axes.unicode_minus'] = False

# ========================== 1. 加载数据 ==========================
if __name__ == "__main__":
    print("=" * 60)
    print("  问题3：单品补货优化 (整数选择 + 2.5kg 下限)")
    print("=" * 60)

    df1 = pd.read_excel(BASE / '附件1.xlsx')
    df2 = pd.read_excel(BASE / '附件2.xlsx', dtype={'单品编码': str})
    df3 = pd.read_excel(BASE / '附件3.xlsx', dtype={'单品编码': str})
    df4 = pd.read_excel(BASE / '附件4.xlsx')

    df1['单品编码'] = df1['单品编码'].astype(str).str.strip()
    df2['单品编码'] = df2['单品编码'].astype(str).str.strip()
    df3['单品编码'] = df3['单品编码'].astype(str).str.strip()

    df2['销售日期'] = pd.to_datetime(df2['销售日期'])
    df3['日期'] = pd.to_datetime(df3['日期'])

    print(f"   附件1(品类): {df1.shape}  |  附件2(流水): {df2.shape}")
    print(f"   附件3(批发): {df3.shape}  |  附件4(损耗): {df4.shape}")

    # ========================== 2. 确定候选单品 ==========================
    print("\n>> 确定6月24-30日可售品种...")

    df2_jun = df2[(df2['销售日期'] >= '2023-06-24') & (df2['销售日期'] <= '2023-06-30')]
    candidate_codes = sorted(df2_jun['单品编码'].unique())
    candidate_info = df1[df1['单品编码'].isin(candidate_codes)][['单品编码', '单品名称', '分类名称']]
    print(f"   候选单品: {len(candidate_codes)} 个")
    print(f"   品类分布: {candidate_info['分类名称'].value_counts().to_dict()}")

    # ========================== 3. 损耗率 (按品类) ==========================
    df4.columns = ['品类编码', '品类名称', '损耗率_pct']
    df4['损耗率'] = df4['损耗率_pct'].astype(float) / 100.0
    loss_map = dict(zip(df4['品类名称'].str.strip(), df4['损耗率']))
    print(f"\n>> 品类损耗率: {loss_map}")

    # ========================== 4. 单品批发价 (近期均价) ==========================
    wholesale_recent = df3[(df3['日期'] >= '2023-04-01') & (df3['日期'] <= '2023-06-30')]
    wp_per_item = wholesale_recent.groupby('单品编码')['批发价格(元/千克)'].mean()
    wp_per_item = wp_per_item[wp_per_item.index.isin(candidate_codes)]
    print(f"\n>> 有批发价的候选单品: {len(wp_per_item)}")

    # ========================== 5. 单品历史售价 & 加成率 ==========================
    sales_recent = df2[(df2['销售日期'] >= '2023-04-01') & (df2['销售日期'] <= '2023-06-30')].copy()
    sales_recent['销售额'] = sales_recent['销售单价(元/千克)'] * sales_recent['销量(千克)']
    sales_recent = sales_recent.merge(df1[['单品编码', '分类名称']], on='单品编码', how='left')

    # 逐单品：加权平均售价
    sku_recent = sales_recent.groupby('单品编码').agg(
        总销量=('销量(千克)', 'sum'),
        总销售额=('销售额', 'sum'),
        分类名称=('分类名称', 'first')
    )
    sku_recent['平均售价'] = sku_recent['总销售额'] / sku_recent['总销量']
    sku_recent = sku_recent[sku_recent.index.isin(candidate_codes)]

    # 逐单品：批发价 + 损耗率 + 有效成本 + 加成率
    sku_pricing = sku_recent.join(wp_per_item.rename('批发均价'))
    sku_pricing = sku_pricing.dropna(subset=['批发均价'])
    sku_pricing['品类'] = sku_pricing['分类名称']
    sku_pricing['损耗率'] = sku_pricing['品类'].map(loss_map)
    sku_pricing['有效成本'] = sku_pricing['批发均价'] / (1 - sku_pricing['损耗率'])
    sku_pricing['历史加成率'] = sku_pricing['平均售价'] / sku_pricing['有效成本'] - 1
    sku_pricing['加成率'] = sku_pricing['历史加成率'].clip(0.05, 1.0)  # 防极端值
    print(f"\n>> 完整定价信息的单品: {len(sku_pricing)}")
    print(sku_pricing[['总销量', '批发均价', '损耗率', '有效成本', '平均售价', '历史加成率', '加成率']].describe().round(3).to_string())

    # ========================== 6. 销量等级分类 ==========================
    print("\n>> 单品销量等级 (畅销/平销/滞销)...")
    daily_all = df2.groupby(['单品编码', pd.Grouper(key='销售日期', freq='D')])['销量(千克)'].sum().reset_index()
    avg_daily = daily_all.groupby('单品编码')['销量(千克)'].mean()
    q33, q66 = avg_daily.quantile(0.33), avg_daily.quantile(0.66)
    print(f"   分界: 滞销<={q33:.2f}, 平销<={q66:.2f}, 畅销>{q66:.2f}")
    level_map = {}
    for code in candidate_codes:
        v = avg_daily.get(code, 0)
        if v <= q33:
            level_map[code] = '滞销'
        elif v <= q66:
            level_map[code] = '平销'
        else:
            level_map[code] = '畅销'
    sku_pricing['销量等级'] = sku_pricing.index.map(level_map)
    print(sku_pricing['销量等级'].value_counts().to_string())

    # ========================== 7. 销量预测 (2023年7月1日，周六) ==========================
    PREDICT_DATE = pd.Timestamp('2023-07-01')
    print(f"\n>> 预测 {PREDICT_DATE.date()} ({PREDICT_DATE.day_name()}) 各单品需求量...")

    predictions = {}

    # 每周六截取函数
    def get_saturday_sales(sku_code):
        mask = (df2['单品编码'] == sku_code) & (df2['销售日期'].dt.dayofweek == 5)  # 5=Saturday
        sat = df2[mask].groupby(df2['销售日期'].dt.date)['销量(千克)'].sum()
        sat.index = pd.to_datetime(sat.index)
        return sat.sort_index()

    # 构建完整日序列的函数
    def build_full_ts(sku_code):
        mask = df2['单品编码'] == sku_code
        sub = df2[mask].groupby(df2['销售日期'].dt.date)['销量(千克)'].sum()
        sub.index = pd.to_datetime(sub.index)
        full_idx = pd.date_range('2020-07-01', '2023-06-30', freq='D')
        ts = pd.Series(0.0, index=full_idx)
        for d in sub.index:
            if d in ts.index:
                ts[d] = sub[d]
        return ts

    for code in sku_pricing.index:
        ts = build_full_ts(code)
        ts_nonzero = ts[ts > 0]

        # 方法1: HoltWinters (>= 90 天有销售)
        if len(ts_nonzero) >= 90:
            try:
                ts_smoothed = ts.replace(0, np.nan).interpolate()
                hw = ExponentialSmoothing(
                    ts_smoothed, seasonal_periods=7, trend='add', seasonal='add',
                    initialization_method='estimated'
                ).fit(optimized=True)
                pred = max(0, hw.forecast(1).iloc[0])
                predictions[code] = {'pred': pred, 'method': 'HoltWinters'}
                continue
            except:
                pass

        # 方法2: 最近4个周六平均值
        sat_sales = get_saturday_sales(code)
        if len(sat_sales) >= 2:
            recent_sat = sat_sales.iloc[-4:] if len(sat_sales) >= 4 else sat_sales.iloc[-2:]
            weights = np.arange(1, len(recent_sat) + 1) / np.arange(1, len(recent_sat) + 1).sum()
            pred = np.average(recent_sat.values, weights=weights)
            predictions[code] = {'pred': max(0, pred), 'method': 'SaturdayAvg'}
            continue

        # 方法3: 近30日均值
        recent_30 = ts.iloc[-30:]
        if recent_30.sum() > 0:
            pred = recent_30.mean()
            predictions[code] = {'pred': max(0, pred), 'method': 'Recent30'}
            continue

        # 兜底: 历史日均
        pred = avg_daily.get(code, 0.5)
        predictions[code] = {'pred': max(0, pred), 'method': 'OverallAvg'}

    sku_pricing['预测日销量'] = sku_pricing.index.map(lambda c: predictions[c]['pred'])
    sku_pricing['预测方法'] = sku_pricing.index.map(lambda c: predictions[c]['method'])

    print(f"   预测方法分布: {sku_pricing['预测方法'].value_counts().to_dict()}")
    print(f"   预测销量: mean={sku_pricing['预测日销量'].mean():.2f}  median={sku_pricing['预测日销量'].median():.2f}  max={sku_pricing['预测日销量'].max():.2f}")

    # ========================== 8. 优化：确定进货量 & 利润 ==========================
    MIN_QTY = 2.5
    N_MIN, N_MAX = 27, 33
    print(f"\n>> 优化: 单品数∈[{N_MIN},{N_MAX}], 单品≥{MIN_QTY}kg, 最大化利润")

    records = []
    for code in sku_pricing.index:
        r = sku_pricing.loc[code]
        D = r['预测日销量']
        w = r['批发均价']
        l = r['损耗率']
        m = r['加成率']
        p = w / (1 - l) * (1 + m)
        x_opt = D / (1 - l)  # 无约束最优进货量

        if x_opt >= MIN_QTY:
            x = x_opt
            sales = D
            profit = p * sales - w * x
            note = ''
        else:
            x_feasible = MIN_QTY
            eff_sales = min(D, x_feasible * (1 - l))
            profit_feasible = p * eff_sales - w * x_feasible
            if profit_feasible > 0:
                x = x_feasible
                sales = eff_sales
                profit = profit_feasible
                note = '>=2.5(有利可图)'
            else:
                x = x_feasible
                sales = eff_sales
                profit = profit_feasible
                note = '>=2.5(亏损)'

        records.append({
            '单品编码': code,
            '单品名称': candidate_info.set_index('单品编码').loc[code, '单品名称'],
            '品类': r['品类'],
            '销量等级': r['销量等级'],
            '批发均价': round(w, 2),
            '损耗率': l,
            '加成率': m,
            '售价': round(p, 2),
            '预测日销量': round(D, 2),
            '预测方法': predictions[code]['method'],
            '进货量': round(x, 2),
            '预期利润': round(profit, 2),
            '备注': note
        })

    result_df = pd.DataFrame(records).sort_values('预期利润', ascending=False).reset_index(drop=True)

    # --- 品类平衡约束: 每品类至少保留 MIN_PER_CAT 个单品 ---
    MIN_PER_CAT = 2

    all_categories = sorted(result_df['品类'].unique())

    # --- MILP 0-1 整数规划 (问题3-C) ---
    print("\n>> 使用 scipy.optimize.milp 进行0-1整数规划...")

    from scipy.optimize import milp, LinearConstraint, Bounds

    n_items = len(result_df)
    c_obj = -result_df['预期利润'].values.astype(float)

    constraints_list = []

    # 约束1: N_MIN <= sum(x_i) <= N_MAX
    A_sum = np.ones((1, n_items))
    constraints_list.append(LinearConstraint(A_sum, lb=N_MIN, ub=N_MAX))

    # 约束2: 每品类至少 MIN_PER_CAT 个
    for cat in all_categories:
        cat_mask = (result_df['品类'] == cat).values.astype(float).reshape(1, -1)
        constraints_list.append(LinearConstraint(cat_mask, lb=MIN_PER_CAT, ub=np.inf))

    bounds = Bounds(lb=np.zeros(n_items), ub=np.ones(n_items))
    integrality = np.ones(n_items)

    result = milp(c=c_obj, constraints=constraints_list, bounds=bounds, integrality=integrality)

    if result.success:
        x_opt = np.round(result.x).astype(int)
        selected_mask = x_opt.astype(bool)
        selected = result_df[selected_mask].copy()
        n_selected = len(selected)
        print(f"   MILP 求解成功: 选中 {n_selected} 个单品, 最优值={-result.fun:.1f}")
    else:
        print(f"   MILP 警告: {result.message}, 回退贪心算法")
        selected_codes = set()
        for cat in all_categories:
            cat_items = result_df[result_df['品类'] == cat].sort_values('预期利润', ascending=False)
            for code in cat_items.head(MIN_PER_CAT)['单品编码']:
                selected_codes.add(code)
        remaining = result_df[~result_df['单品编码'].isin(selected_codes)]
        remaining = remaining[remaining['预期利润'] > 0]
        while len(selected_codes) < N_MAX and len(remaining) > 0:
            best = remaining.iloc[0]
            selected_codes.add(best['单品编码'])
            remaining = remaining[remaining['单品编码'] != best['单品编码']]
        selected = result_df[result_df['单品编码'].isin(selected_codes)].copy()
        n_selected = len(selected)
        if n_selected < N_MIN:
            extra = result_df[~result_df['单品编码'].isin(selected_codes)].head(N_MIN - n_selected)
            selected = pd.concat([selected, extra], ignore_index=True)
            n_selected = len(selected)

    print(f"\n   选定单品数: {n_selected}")
    print(f"   预期总利润: {selected['预期利润'].sum():,.1f} 元")
    print(f"   总进货量:   {selected['进货量'].sum():,.1f} kg")
    print(f"   预测总销量: {selected['预测日销量'].sum():,.1f} kg")

    # ========================== 9. 明细输出 ==========================
    print("\n" + "=" * 60)
    print("  选定单品详单")
    print("=" * 60)
    cols = ['单品名称', '品类', '销量等级', '预测日销量', '进货量', '售价', '预期利润', '预测方法']
    print(selected[cols].to_string(index=False))

    # 品类汇总
    cat_summary = selected.groupby('品类').agg(
        单品数=('单品编码', 'count'),
        总进货量=('进货量', 'sum'),
        总预期利润=('预期利润', 'sum')
    ).round(1)
    cat_summary['平均利润/单品'] = (cat_summary['总预期利润'] / cat_summary['单品数']).round(1)
    print("\n品类汇总:")
    print(cat_summary.to_string())

    # 销量等级分布
    level_summary = selected.groupby('销量等级').agg(
        单品数=('单品编码', 'count'),
        总进货量=('进货量', 'sum'),
        总预期利润=('预期利润', 'sum')
    ).round(1)
    print("\n销量等级分布:")
    print(level_summary.to_string())

    # ========================== 10. 可视化 ==========================
    print("\n>> 画图...")

    # --- (a) 利润柱状图 Top15 ---
    fig, ax = plt.subplots(figsize=(14, 6))
    top15 = selected.head(15).iloc[::-1]
    colors_top = plt.cm.RdYlGn((top15['预期利润'].values - top15['预期利润'].min()) /
                                (top15['预期利润'].max() - top15['预期利润'].min() + 0.1))
    bars = ax.barh(range(len(top15)), top15['预期利润'].values, color=colors_top)
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(top15['单品名称'].values, fontsize=9)
    ax.set_xlabel('预期利润 (元)')
    ax.set_title(f'Top 15 单品预期利润 (7月1日) — 总利润={selected["预期利润"].sum():.0f}元', fontsize=13)
    for bar, val in zip(bars, top15['预期利润'].values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{val:.0f}', va='center', fontsize=8)
    plt.tight_layout()
    fig.savefig(OUTPUT / '单品利润Top15.png', dpi=150)
    plt.close()
    print("   [OK] 单品利润Top15")

    # --- (b) 销量 vs 进货量 ---
    fig, ax = plt.subplots(figsize=(14, 7))
    x_idx = np.arange(len(selected))
    width = 0.35
    ax.bar(x_idx - width / 2, selected['预测日销量'].values, width, label='预测销量(kg)', color='steelblue', alpha=0.85)
    ax.bar(x_idx + width / 2, selected['进货量'].values, width, label='进货量(kg)', color='coral', alpha=0.85)
    ax.set_xlabel('单品 (按利润降序)')
    ax.set_ylabel('重量 (kg)')
    ax.set_title(f'预测销量 vs 进货量 ({n_selected}个单品)', fontsize=13)
    ax.legend()
    ax.set_xticks(x_idx[::3])
    ax.set_xticklabels(selected['单品名称'].values[::3], rotation=45, ha='right', fontsize=7)
    plt.tight_layout()
    fig.savefig(OUTPUT / '销量vs进货量.png', dpi=150)
    plt.close()
    print("   [OK] 销量vs进货量")

    # --- (c) 品类利润饼图 ---
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(cat_summary['总预期利润'].values,
           labels=cat_summary.index,
           autopct='%1.1f%%',
           colors=plt.cm.Set2(np.linspace(0, 1, len(cat_summary))),
           startangle=90,
           explode=[0.02] * len(cat_summary))
    ax.set_title('各品类预期利润占比', fontsize=13)
    plt.tight_layout()
    fig.savefig(OUTPUT / '品类利润占比.png', dpi=150)
    plt.close()
    print("   [OK] 品类利润占比")

    # --- (d) 利润排序散点图(标记销量等级) ---
    fig, ax = plt.subplots(figsize=(12, 6))
    level_colors = {'畅销': '#2ecc71', '平销': '#f39c12', '滞销': '#e74c3c'}
    for level in ['畅销', '平销', '滞销']:
        sub = selected[selected['销量等级'] == level]
        if len(sub) > 0:
            ax.scatter(range(len(sub)), sub['预期利润'].values,
                       c=level_colors[level], label=level, s=60, alpha=0.8, edgecolors='black', linewidth=0.3)
    ax.set_xlabel('排名')
    ax.set_ylabel('预期利润 (元)')
    ax.set_title('单品利润排序分布 (按销量等级着色)', fontsize=13)
    ax.legend()
    plt.tight_layout()
    fig.savefig(OUTPUT / '利润等级分布.png', dpi=150)
    plt.close()
    print("   [OK] 利润等级分布")

    # ========================== 11. 输出 Excel ==========================
    selected_detailed = selected.copy()
    selected_detailed['加成率'] = selected_detailed['加成率'].apply(lambda x: f'{x:.1%}')
    selected_detailed['损耗率'] = selected_detailed['损耗率'].apply(lambda x: f'{x:.1%}')
    selected_detailed.to_excel(OUTPUT / '单品补货决策.xlsx', index=False)
    cat_summary.to_excel(OUTPUT / '品类汇总.xlsx')
    level_summary.to_excel(OUTPUT / '销量等级汇总.xlsx')

    print("\n" + "=" * 60)
    print(f"  问题3 完成! 选定 {n_selected} 个单品, 总预期利润: {selected['预期利润'].sum():,.1f} 元")
    print("=" * 60)
    print("\n输出文件:")
    for f in sorted(OUTPUT.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"   {f.name} ({size_kb:.1f} KB)")
