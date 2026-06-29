import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

# ========================== 配置 ==========================
BASE = Path(__file__).parent if '__file__' in dir() else Path.cwd()
OUTPUT = BASE / 'output_2'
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

# ========================== 1. 加载 & 清洗 ==========================
if __name__ == "__main__":
    print("=" * 60)
    print("  问题2：品类级时序预测 + 成本加成定价 + 补货决策")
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

    df_sales = df2.merge(df1[['单品编码', '分类名称']], on='单品编码', how='left').dropna(subset=['分类名称'])
    df_wholesale = df3.merge(df1[['单品编码', '分类名称']], on='单品编码', how='left').dropna(subset=['分类名称'])

    loss_rates = dict(zip(df4.iloc[:, 1].astype(str).str.strip(), df4.iloc[:, 2].astype(float) / 100.0))
    categories = sorted(df_sales['分类名称'].unique())
    print(f"   品类: {categories}")
    print(f"   损耗率: {loss_rates}")

    # ========================== 2. 构建品类日销量时序 ==========================
    cat_daily_pivot = (
        df_sales.groupby(['分类名称', pd.Grouper(key='销售日期', freq='D')])['销量(千克)']
        .sum().reset_index()
        .pivot(index='销售日期', columns='分类名称', values='销量(千克)')
    )
    date_range_full = pd.date_range('2020-07-01', '2023-06-30', freq='D')
    cat_daily_pivot = cat_daily_pivot.reindex(date_range_full).fillna(0)
    cat_daily_pivot.index.name = '日期'

    print(f"   日期: {date_range_full[0].date()} ~ {date_range_full[-1].date()} ({len(date_range_full)} 天)")

    # ========================== 3. 时序分解 ==========================
    print("\n>> 时序分解...")
    fig, axes_all = plt.subplots(len(categories), 4, figsize=(24, 3 * len(categories)))
    for i, cat in enumerate(categories):
        ts = cat_daily_pivot[cat].replace(0, np.nan).interpolate()
        result = seasonal_decompose(ts, model='additive', period=7, extrapolate_trend='freq')
        axes_all[i, 0].plot(ts.values, linewidth=0.5);        axes_all[i, 0].set_title(f'{cat} 原始')
        axes_all[i, 1].plot(result.trend, linewidth=0.5, color='red'); axes_all[i, 1].set_title('趋势')
        axes_all[i, 2].plot(result.seasonal[:28], linewidth=0.5, color='green'); axes_all[i, 2].set_title('周季节(前28天)')
        axes_all[i, 3].plot(result.resid, linewidth=0.3, color='gray'); axes_all[i, 3].set_title('残差')
        for ax in axes_all[i]:
            ax.tick_params(labelsize=7)
    plt.suptitle('各品类日销量时序分解 (additive, period=7)', fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT / '时序分解.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK]")

    # ========================== 4. Holt-Winters 预测 ==========================
    print("\n>> Holt-Winters 预测 (7天)...")

    forecast_dates = pd.date_range('2023-07-01', '2023-07-07', freq='D')

    # 用最后30天回测
    backtest_window = 30
    backtest_actual_dates = date_range_full[-backtest_window:]

    results = {}

    for cat in categories:
        ts_raw = cat_daily_pivot[cat].replace(0, np.nan).interpolate()
        print(f"\n   {cat}:")

        # 拟合
        hw = ExponentialSmoothing(
            ts_raw, seasonal_periods=7, trend='add', seasonal='add',
            initialization_method='estimated'
        ).fit(optimized=True)

        forecast_7d = np.maximum(hw.forecast(7).values, 0)
        print(f"      预测(7天): {[f'{v:.1f}' for v in forecast_7d]}")

        # 回测（简单版：训练到最后30天前，滚动预测30天）
        train_cut = date_range_full[-backtest_window - 1]
        train_ts = ts_raw[ts_raw.index <= train_cut]
        bt_actual, bt_pred = [], []
        for bt_date in backtest_actual_dates:
            if bt_date > train_ts.index[-1] + pd.Timedelta(days=30):
                break
            try:
                m = ExponentialSmoothing(
                    train_ts, seasonal_periods=7, trend='add', seasonal='add',
                    initialization_method='estimated'
                ).fit(optimized=True)
                bt_pred.append(m.forecast(1).iloc[0])
                bt_actual.append(ts_raw.loc[bt_date])
                train_ts = pd.concat([train_ts, pd.Series({bt_date: ts_raw.loc[bt_date]})])
            except:
                pass

        mape = mean_absolute_percentage_error(bt_actual, bt_pred) * 100 if bt_pred else np.nan
        mae = mean_absolute_error(bt_actual, bt_pred) if bt_pred else np.nan
        print(f"      回测 MAPE={mape:.1f}%  MAE={mae:.1f}kg")

        results[cat] = {'forecast': forecast_7d, 'ts': ts_raw,
                        'mape': mape, 'mae': mae, 'bt_actual': bt_actual, 'bt_pred': bt_pred}

    # ========================== 4b. 年度季节性修正 (问题2-F) ==========================
    print("\n" + "=" * 60)
    print("  年度季节性建模 (月度因子修正 Holt-Winters)")
    print("=" * 60)

    cat_monthly_demand = df_sales.groupby([df_sales['销售日期'].dt.month, '分类名称'])['销量(千克)'].sum().reset_index()
    cat_monthly_demand.columns = ['月份', '品类', '月销量']
    cat_monthly_demand['天数'] = cat_monthly_demand['月份'].map({
        1: 31 * 3, 2: 28 * 3 + 1, 3: 31 * 3, 4: 30 * 3, 5: 31 * 3, 6: 30 * 3,
        7: 31 * 3, 8: 31 * 3, 9: 30 * 3, 10: 31 * 3, 11: 30 * 3, 12: 31 * 3
    })
    cat_monthly_demand['月均日销'] = cat_monthly_demand['月销量'] / cat_monthly_demand['天数']
    overall_avg = cat_monthly_demand.groupby('品类')['月均日销'].transform('mean')
    cat_monthly_demand['月度因子'] = cat_monthly_demand['月均日销'] / overall_avg

    monthly_factors = {}
    for cat in categories:
        sub = cat_monthly_demand[cat_monthly_demand['品类'] == cat]
        monthly_factors[cat] = dict(zip(sub['月份'], sub['月度因子']))

    july_factor = {cat: monthly_factors[cat].get(7, 1.0) for cat in categories}
    print("   7月季节性因子:")
    for cat in categories:
        print(f"      {cat}: {july_factor[cat]:.3f}")

    adj_forecasts = {}
    for cat in categories:
        fc = results[cat]['forecast']
        adj_fc = fc * july_factor[cat]
        adj_forecasts[cat] = adj_fc
        results[cat]['forecast_adj'] = adj_fc
        print(f"      {cat}: 原预测={fc.mean():.1f} -> 季节修正={adj_fc.mean():.1f} kg/天")

    month_factors_df = pd.DataFrame([
        {'品类': cat, '月份': m, '月度因子': round(f, 3)}
        for cat, factors in monthly_factors.items()
        for m, f in factors.items()
    ])
    month_factors_df.to_excel(OUTPUT / '月度季节性因子.xlsx', index=False)

    # 月度季节性因子可视化
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, cat in enumerate(categories):
        months = sorted(monthly_factors[cat].keys())
        factors = [monthly_factors[cat][m] for m in months]
        ax = axes[i]
        ax.bar(months, factors, color=plt.cm.coolwarm(np.array(factors) / max(factors)), edgecolor='white')
        ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.8)
        ax.set_title(cat, fontsize=11)
        ax.set_xlabel('月份'); ax.set_ylabel('月度因子')
        ax.set_xticks(months)
    plt.suptitle('各品类月度季节性因子 (4-10月旺季)', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '月度季节性因子.png', dpi=150)
    plt.close()
    print("   [OK] 月度季节性因子图表")

    # ========================== 5. 成本加成定价 & 弹性回归 ==========================
    print("\n" + "=" * 60)
    print("  成本加成定价 & 价格-销量弹性分析 (问题2-D)")
    print("=" * 60)

    # 近期实际售价（加权均价）
    df_sales_recent = df_sales[(df_sales['销售日期'] >= '2023-04-01') & (df_sales['销售日期'] <= '2023-06-30')]
    df_sales_recent['销售额'] = df_sales_recent['销售单价(元/千克)'] * df_sales_recent['销量(千克)']
    sku_summary = df_sales_recent.groupby('分类名称').agg(总销售额=('销售额', 'sum'), 总销量=('销量(千克)', 'sum'))
    sku_summary['平均售价'] = sku_summary['总销售额'] / sku_summary['总销量']

    # 近期批发价（最后3个月）—— 销量加权平均
    recent_w = df_wholesale[(df_wholesale['日期'] >= '2023-04-01') & (df_wholesale['日期'] <= '2023-06-30')]
    item_recent_wp = recent_w.groupby('单品编码')['批发价格(元/千克)'].mean()
    item_recent_qty = df_sales_recent.groupby('单品编码').agg(
        总销量=('销量(千克)', 'sum'),
        分类名称=('分类名称', 'first')
    )
    item_combined = item_recent_qty.merge(item_recent_wp.rename('批发均价'), on='单品编码', how='inner')
    item_combined['加权额'] = item_combined['批发均价'] * item_combined['总销量']
    cat_wp_agg = item_combined.groupby('分类名称').agg(总加权额=('加权额', 'sum'), 总销量=('总销量', 'sum'))
    cat_wholesale_avg = (cat_wp_agg['总加权额'] / cat_wp_agg['总销量']).round(2)

    print("\n   各品类成本-售价分析:")
    rows = []
    for cat in categories:
        wp = cat_wholesale_avg.get(cat, 5.0)
        loss = loss_rates.get(cat, 0.15)
        eff_cost = wp / (1 - loss)
        avg_price = sku_summary.loc[cat, '平均售价'] if cat in sku_summary.index else eff_cost * 1.5
        hist_markup = avg_price / eff_cost - 1 if eff_cost > 0 else 0.5
        rows.append({
            '品类': cat, '批发均价': round(wp, 2), '损耗率': loss,
            '有效成本': round(eff_cost, 2), '实际均价': round(avg_price, 2),
            '历史加成率': hist_markup
        })
        print(f"      {cat}: 批发={wp:.2f}  损耗={loss:.0%}  有效成本={eff_cost:.2f}  "
              f"售价={avg_price:.2f}  加成率={hist_markup:.1%}")
    pricing_info = pd.DataFrame(rows)

    # --- 5a. 价格-销量弹性回归 ---
    print("\n>> 5a. 价格-销量弹性回归 (log Q = α + β·log P)...")

    from sklearn.linear_model import LinearRegression

    elasticity_results = {}
    cat_daily_price_qty = df_sales_recent.groupby(
        [df_sales_recent['销售日期'].dt.date, '分类名称']
    ).agg(
        日销量=('销量(千克)', 'sum'),
        日销额=('销售额', 'sum')
    ).reset_index()
    cat_daily_price_qty['日均价'] = cat_daily_price_qty['日销额'] / cat_daily_price_qty['日销量']

    for cat in categories:
        sub = cat_daily_price_qty[cat_daily_price_qty['分类名称'] == cat].copy()
        if len(sub) < 30:
            elasticity_results[cat] = {'elasticity': None, 'r2': None, 'model': None}
            continue
        sub = sub[(sub['日销量'] > 0) & (sub['日均价'] > 0)]
        logQ = np.log(sub['日销量'].values)
        logP = np.log(sub['日均价'].values)
        if len(logQ) < 10:
            elasticity_results[cat] = {'elasticity': None, 'r2': None, 'model': None}
            continue
        lr = LinearRegression().fit(logP.reshape(-1, 1), logQ)
        beta = lr.coef_[0]
        r2 = lr.score(logP.reshape(-1, 1), logQ)
        elasticity_results[cat] = {
            'elasticity': -beta,
            'r2': r2,
            'intercept': lr.intercept_,
            'model': lr
        }
        sign = '+' if beta > 0 else ''
        print(f"      {cat}: lnQ = {lr.intercept_:.2f} {sign}{beta:.3f}*lnP, elastic={-beta:.3f}, R2={r2:.3f}")

    elasticity_df = pd.DataFrame([
        {'品类': c, '需求弹性': round(d['elasticity'], 3), 'R2': round(d['r2'], 3),
         '样本数': len(cat_daily_price_qty[cat_daily_price_qty['分类名称'] == c])}
        for c, d in elasticity_results.items()
    ])
    elasticity_df.to_excel(OUTPUT / '价格弹性分析.xlsx', index=False)

    # 弹性散点图
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, cat in enumerate(categories):
        ax = axes[i]
        sub = cat_daily_price_qty[cat_daily_price_qty['分类名称'] == cat].copy()
        sub = sub[(sub['日销量'] > 0) & (sub['日均价'] > 0)]
        ax.scatter(sub['日均价'], sub['日销量'], alpha=0.3, s=15)
        e = elasticity_results.get(cat, {})
        if e.get('model'):
            prices = np.linspace(sub['日均价'].min(), sub['日均价'].max(), 100)
            Q_pred = np.exp(e['intercept'] + e['model'].coef_[0] * np.log(prices))
            ax.plot(prices, Q_pred, 'r-', linewidth=2, label=f"弹性={e['elasticity']:.2f}")
        ax.set_xlabel('日均价(元/kg)'); ax.set_ylabel('日销量(kg)')
        ax.set_title(f'{cat} (R2={e.get("r2", 0):.2f})'); ax.legend(fontsize=8)
    plt.suptitle('各品类价格-销量弹性分析', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '价格弹性散点图.png', dpi=150)
    plt.close()
    print("   [OK] 价格弹性散点图")

    # ========================== 5b. 7天统一加成率优化 — 双价格模型 ==========================
    print("\n" + "=" * 60)
    print("  7天统一加成率优化 — 双价格模型 (正常售价 + 打折清仓)")
    print("=" * 60)

    # 辅助函数：计算某品类在给定加成率下7天的总利润及每日明细
    def compute_7day_dualprice(mk, cat, info, e_data, forecasts_7d, delta=0.5):
        wp_val = info['批发均价']
        loss_val = info['损耗率']
        eff_cost_val = info['有效成本']
        hist_mk_val = info['历史加成率']
        c_disc = 0.60  # 折扣系数 = 0.6 (统一6折清仓，与损耗无关的固定回收率)

        P = eff_cost_val * (1 + mk)
        P_hist = eff_cost_val * (1 + hist_mk_val)

        daily_details = []
        for D_base in forecasts_7d:
            if D_base <= 0:
                daily_details.append({'D': 0, 'D_adj': 0, 'Q': 0, 'full_sales': 0, 'disc_sales': 0, 'profit': 0})
                continue

            # 价格弹性调整需求 (R2<0.1时使用弹性下限2.5, 蔬菜需求弹性通常1.5-3.0)
            e_val = e_data.get('elasticity')
            e_r2 = e_data.get('r2', 0) if e_data else 0
            ELASTICITY_FLOOR = 2.5
            if e_val and e_r2 >= 0.1:
                D = D_base * (P / P_hist) ** (-e_val)
            elif e_val and e_r2 < 0.1 and e_val > 0.01:
                D = D_base * (P / P_hist) ** (-ELASTICITY_FLOOR)
            else:
                D = D_base * (1 - 0.8 * mk)  # 无弹性数据时假设较强价格敏感性
            D = max(0, D)

            # 报童模型：判断是否值得为打折多进货
            disc_margin = c_disc * P * (1 - loss_val) - wp_val  # 打折边际利润
            if disc_margin > 0:
                Q = D * (1 + delta) / (1 - loss_val)  # 多进delta倍需求的量做打折
            else:
                Q = D / (1 - loss_val)

            S = Q * (1 - loss_val)  # 实际可售量
            full_sales_t = min(S, D)
            disc_capacity = delta * D  # 打折容量上限
            disc_sales_t = min(max(0, S - D), disc_capacity)
            # 超出打折容量的部分无价值 (浪费)
            waste_t = max(0, S - D - disc_capacity)

            profit_t = P * full_sales_t + c_disc * P * disc_sales_t - wp_val * Q
            daily_details.append({
                'D': D, 'Q': Q, 'S': S, 'full_sales': full_sales_t, 'disc_sales': disc_sales_t,
                'waste': waste_t, 'profit': profit_t
            })

        total_profit = sum(d['profit'] for d in daily_details)
        total_order = sum(d['Q'] for d in daily_details)
        total_full_sales = sum(d['full_sales'] for d in daily_details)
        total_disc_sales = sum(d['disc_sales'] for d in daily_details)
        total_waste = sum(d['waste'] for d in daily_details)
        return {
            'total_profit': total_profit,
            'total_order': total_order,
            'total_full_sales': total_full_sales,
            'total_disc_sales': total_disc_sales,
            'total_waste': total_waste,
            'discount_coeff': c_disc,
            'price': P,
            'daily': daily_details
        }

    markup_range = np.linspace(0.05, 1.00, 96)  # 扩展到100%搜索真正的极值点
    DELTA = 0.5
    optimal_markups = {}

    for cat in categories:
        info = pricing_info[pricing_info['品类'] == cat].iloc[0]
        e_data = elasticity_results.get(cat, {})
        hist_markup = info['历史加成率']
        forecasts_7d = results[cat]['forecast_adj']

        profits_7d = []
        best_result = None
        best_mk = 0.05

        for mk in markup_range:
            r = compute_7day_dualprice(mk, cat, info, e_data, forecasts_7d, delta=DELTA)
            profits_7d.append(r['total_profit'])
            if best_result is None or r['total_profit'] > best_result['total_profit']:
                best_result = r
                best_mk = mk

        profits_7d = np.array(profits_7d)

        # 历史加成率的7日利润
        hist_idx = np.argmin(np.abs(markup_range - hist_markup)) if 0.05 <= hist_markup <= 0.80 else 0
        hist_7d_profit = profits_7d[hist_idx]

        disc_margin_check = best_result['discount_coeff'] * best_result['price'] * (1 - info['损耗率']) - info['批发均价']
        optimal_markups[cat] = {
            'optimal_markup': best_mk,
            'optimal_price': best_result['price'],
            'total_7d_profit': best_result['total_profit'],
            'total_7d_order': best_result['total_order'],
            'total_7d_full_sales': best_result['total_full_sales'],
            'total_7d_disc_sales': best_result['total_disc_sales'],
            'total_7d_waste': best_result['total_waste'],
            'discount_coeff': best_result['discount_coeff'],
            'disc_worth': disc_margin_check > 0,
            'hist_markup': hist_markup,
            'hist_7d_profit': hist_7d_profit,
            'profit_improvement': best_result['total_profit'] - hist_7d_profit,
            'daily_details': best_result['daily'],
            'profits_curve': profits_7d  # 保存完整曲线
        }
        disc_flag = '[打折有利]' if optimal_markups[cat]['disc_worth'] else '[仅原价]'
        print(f"   {cat}: 历史加成率={hist_markup:.1%}  最优加成率={best_mk:.1%}  7日利润={best_result['total_profit']:,.0f}元  "
              f"折扣率={best_result['discount_coeff']:.0%}  {disc_flag}")

    good_cats = [c for c, d in elasticity_results.items() if d.get('r2') is not None and d['r2'] >= 0.1]
    print(f"\n   采用弹性模型(R2>=0.1): {', '.join(good_cats) if good_cats else '无'}")
    print("   R2<0.1的品类使用弹性下限2.5 (蔬菜需求弹性通常1.5-3.0)")
    print("   无弹性数据的品类采用 D=D0*(1-0.8*mk)")
    print(f"   打折清仓容量: 最多 {DELTA:.0%} × 需求以折扣价出售")

    markup_opt_df = pd.DataFrame([
        {
            '品类': c,
            '历史加成率': f"{d['hist_markup']:.1%}",
            '最优加成率': f"{d['optimal_markup']:.1%}",
            '最优售价(元/kg)': round(d['optimal_price'], 2),
            '折扣系数': f"{d['discount_coeff']:.0%}",
            '历史7日利润(元)': round(d['hist_7d_profit'], 1),
            '最优7日利润(元)': round(d['total_7d_profit'], 1),
            '利润提升(元)': round(d['profit_improvement'], 1),
            '7日正常销量(kg)': round(d['total_7d_full_sales'], 1),
            '7日打折销量(kg)': round(d['total_7d_disc_sales'], 1),
            '7日浪费(kg)': round(d['total_7d_waste'], 1),
        }
        for c, d in optimal_markups.items()
    ])
    markup_opt_df.to_excel(OUTPUT / '最优加成率.xlsx', index=False)

    # 敏感性曲线图 (7日总利润 vs 加成率)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, cat in enumerate(categories):
        ax = axes[i]
        d = optimal_markups[cat]
        best_mk = d['optimal_markup']
        hist_mk = d['hist_markup']
        ax.plot(markup_range * 100, d['profits_curve'], 'steelblue', linewidth=1.5)
        ax.axvline(x=best_mk * 100, color='red', linestyle='--', linewidth=1.5, label=f'最优={best_mk:.1%}')
        ax.axvline(x=hist_mk * 100, color='gray', linestyle=':', linewidth=1.5, label=f'历史={hist_mk:.1%}')
        ax.set_xlabel('加成率(%)'); ax.set_ylabel('7日总利润(元)')
        ax.set_title(f'{cat} (折扣率={d["discount_coeff"]:.0%})'); ax.legend(fontsize=8)
    plt.suptitle('各品类加成率 vs 7日总利润 敏感性曲线 (双价格模型)', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '加成率敏感性曲线.png', dpi=150)
    plt.close()
    print("   [OK] 加成率敏感性曲线")

    # ========================== 6. 计算补货量 & 利润 (双价格模型, 7天统一定价) ==========================
    print("\n>> 预测期 (2023.07.01-07.07) 决策 (双价格模型)...")

    all_records = []
    for cat in categories:
        info = pricing_info[pricing_info['品类'] == cat].iloc[0]
        wp = info['批发均价']
        loss = info['损耗率']
        eff_cost = info['有效成本']
        e_data = elasticity_results.get(cat, {})
        hist_mk = info['历史加成率']
        markup = optimal_markups[cat]['optimal_markup']
        selling_price = eff_cost * (1 + markup)
        c_disc = optimal_markups[cat]['discount_coeff']
        disc_flag = optimal_markups[cat]['disc_worth']

        forecast = results[cat]['forecast_adj']
        for d_idx, day in enumerate(forecast_dates):
            D_base = forecast[d_idx]

            e_val = e_data.get('elasticity') if e_data else None
            e_r2 = e_data.get('r2', 0) if e_data else 0
            ELASTICITY_FLOOR = 2.5
            if e_val and e_r2 >= 0.1:
                D = D_base * (selling_price / (eff_cost * (1 + hist_mk))) ** (-e_val)
            elif e_val and e_r2 < 0.1 and e_val > 0.01:
                D = D_base * (selling_price / (eff_cost * (1 + hist_mk))) ** (-ELASTICITY_FLOOR)
            else:
                D = D_base * (1 - 0.8 * markup)
            D = max(0, D)

            # 报童最优进货量
            disc_margin = c_disc * selling_price * (1 - loss) - wp
            if disc_margin > 0:
                order_qty = D * (1 + DELTA) / (1 - loss)
            else:
                order_qty = D / (1 - loss)

            S = order_qty * (1 - loss)
            full_sales = min(S, D)
            disc_capacity = DELTA * D
            disc_sales = min(max(0, S - D), disc_capacity)

            revenue_normal = selling_price * full_sales
            revenue_disc = c_disc * selling_price * disc_sales
            cost = wp * order_qty
            profit = revenue_normal + revenue_disc - cost

            all_records.append({
                '日期': day.strftime('%m-%d'), '品类': cat,
                '预测需求': round(D, 1), '进货量': round(order_qty, 1),
                '正常销量': round(full_sales, 1), '打折销量': round(disc_sales, 1),
                '有效成本': round(eff_cost, 2), '加成率': f"{markup:.1%}",
                '售价(正常)': round(selling_price, 2), '折扣价': round(c_disc * selling_price, 2),
                '正常收入': round(revenue_normal, 1), '打折收入': round(revenue_disc, 1),
                '总成本': round(cost, 1), '利润': round(profit, 1)
            })

    result_df = pd.DataFrame(all_records)
    total_profit = result_df['利润'].sum()
    total_order = result_df['进货量'].sum()
    total_full = result_df['正常销量'].sum()
    total_disc = result_df['打折销量'].sum()
    print(f"\n   7天总预期利润: {total_profit:,.1f} 元")
    print(f"   7天总进货量:   {total_order:,.1f} kg")
    print(f"   7天正常销量:   {total_full:,.1f} kg ({total_full/total_order*100:.1f}%)")
    print(f"   7天打折销量:   {total_disc:,.1f} kg ({(total_disc/total_order*100):.1f}%)")
    print(f"   7天利润提升:   {sum(d['profit_improvement'] for d in optimal_markups.values()):,.0f} 元 (vs 历史加成率)")

    daily = result_df.groupby('日期').agg(
        日利润=('利润', 'sum'), 日进货量=('进货量', 'sum'),
        正常销量=('正常销量', 'sum'), 打折销量=('打折销量', 'sum')
    ).round(1)
    print("\n   逐日汇总:")
    print(daily.to_string())

    # ========================== 7. 可视化 ==========================
    print("\n>> 画图...")

    # --- 预测图 ---
    fig, axes = plt.subplots(3, 2, figsize=(20, 14))
    axes = axes.flatten()
    colors = plt.cm.Set2(np.linspace(0, 1, len(categories)))
    for i, cat in enumerate(categories):
        ax = axes[i]
        ts = results[cat]['ts']
        fc = results[cat]['forecast']
        fc_adj = results[cat].get('forecast_adj', fc)
        sub = ts.iloc[-90:]
        ax.plot(sub.index, sub.values, color=colors[i], linewidth=0.8)
        ax.plot(forecast_dates, fc, 'ro--', markersize=5, linewidth=1.5, alpha=0.6, label='HW原始')
        ax.plot(forecast_dates, fc_adj, 'go-', markersize=6, linewidth=2, label='季节修正')
        std90 = ts.iloc[-90:].std()
        ax.fill_between(forecast_dates, np.maximum(fc_adj - 1.96 * std90, 0), fc_adj + 1.96 * std90,
                        alpha=0.2, color='green')
        for j, v in enumerate(fc_adj):
            ax.annotate(f'{v:.0f}', (forecast_dates[j], v),
                        textcoords="offset points", xytext=(0, 10), fontsize=7, ha='center', color='green')
        ax.set_title(f'{cat}  (MAPE={results[cat]["mape"]:.1f}%  f(7月)={july_factor[cat]:.2f})', fontsize=10)
        ax.set_ylabel('日销量(kg)')
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, loc='upper left')
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%m-%d'))
    plt.suptitle('2023.07.01-07.07 各品类日销量预测 (HW + 月度季节性修正)', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '品类预测图.png', dpi=150)
    plt.close()

    # --- 利润&进货量堆叠图 & 正常/打折销量 ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))
    p1 = result_df.pivot(index='日期', columns='品类', values='利润')
    p1.plot(kind='bar', stacked=True, ax=ax1, colormap='Set2')
    ax1.set_title('每日各品类预期利润'); ax1.set_ylabel('利润(元)')
    ax1.legend(fontsize=7, bbox_to_anchor=(1.05, 1), loc='upper left')

    p2 = result_df.pivot(index='日期', columns='品类', values='进货量')
    p2.plot(kind='bar', stacked=True, ax=ax2, colormap='Set2')
    ax2.set_title('每日各品类进货量'); ax2.set_ylabel('进货量(kg)')
    ax2.legend().set_visible(False)

    p3_full = result_df.pivot(index='日期', columns='品类', values='正常销量')
    p3_disc = result_df.pivot(index='日期', columns='品类', values='打折销量')
    bottom_vals = None
    for col in p3_full.columns:
        vals = p3_full[col] if col in p3_full else 0
        ax3.bar(p3_full.index, vals, bottom=bottom_vals, label=f'{col}(正)', alpha=0.85)
        if col in p3_disc.columns:
            disc_vals = p3_disc[col]
            ax3.bar(p3_disc.index, disc_vals, bottom=bottom_vals + vals if bottom_vals is not None else vals,
                    label=f'{col}(折)', alpha=0.45, hatch='//')
    ax3.set_title('每日正常/打折销量'); ax3.set_ylabel('销量(kg)')
    ax3.legend(fontsize=6, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    fig.savefig(OUTPUT / '利润补货堆叠图.png', dpi=150)
    plt.close()

    # --- 回测对比图 ---
    fig, axes = plt.subplots(3, 2, figsize=(20, 14))
    axes = axes.flatten()
    for i, cat in enumerate(categories):
        ax = axes[i]
        ts = results[cat]['ts']
        bt_act = results[cat]['bt_actual'] if results[cat]['bt_actual'] else []
        bt_pred = results[cat]['bt_pred'] if results[cat]['bt_pred'] else []
        bt_dates = ts.index[-len(bt_act):] if len(bt_act) > 0 else []
        ax.plot(ts.index[-60:], ts.values[-60:], 'k-', linewidth=0.8, label='实际')
        if bt_dates is not None and len(bt_dates) > 0:
            ax.plot(bt_dates, bt_pred, 'r--', linewidth=1, label='回测预测')
        ax.set_title(f'{cat} (MAPE={results[cat]["mape"]:.1f}%)', fontsize=11)
        ax.legend(fontsize=8); ax.tick_params(labelsize=8)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%m-%d'))
    plt.suptitle('回测对比: 历史 vs 预测', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '回测对比图.png', dpi=150)
    plt.close()

    # --- 周季节性模式 ---
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    axes = axes.flatten()
    for i, cat in enumerate(categories):
        ts = results[cat]['ts']
        dow_avg = ts.groupby(ts.index.dayofweek).mean()
        ax = axes[i]
        ax.bar(['周一', '周二', '周三', '周四', '周五', '周六', '周日'], dow_avg.values,
               color=plt.cm.Set2(i))
        ax.set_title(f'{cat} 周均销量模式', fontsize=11)
        ax.set_ylabel('平均销量(kg)')
    plt.suptitle('各品类一周各天平均销量', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '周模式.png', dpi=150)
    plt.close()

    # ========================== 8. 输出 Excel ==========================
    result_df.to_excel(OUTPUT / '补货定价决策.xlsx', index=False)
    daily.to_excel(OUTPUT / '逐日汇总.xlsx')
    pricing_info.to_excel(OUTPUT / '历史定价分析.xlsx', index=False)

    cat_summary = result_df.groupby('品类').agg(
        总利润=('利润', 'sum'), 总进货=('进货量', 'sum'),
        正常销量=('正常销量', 'sum'), 打折销量=('打折销量', 'sum'),
        正常收入=('正常收入', 'sum'), 打折收入=('打折收入', 'sum'),
        正常售价=('售价(正常)', 'mean'), 折扣价=('折扣价', 'mean')
    ).round(1)
    cat_summary.to_excel(OUTPUT / '品类汇总.xlsx')

    print(f"\n   [OK] 所有图表!")

    print("\n" + "=" * 60)
    print(f"  问题2 完成! 7天总利润: {total_profit:,.1f} 元")
    print("=" * 60)
    for f in sorted(OUTPUT.iterdir()):
        print(f"    {f.name}")
