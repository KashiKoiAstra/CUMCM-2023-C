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

# ========================== 配置 ==========================
BASE = Path(__file__).parent if '__file__' in dir() else Path.cwd()
OUTPUT = BASE / 'output_1'
OUTPUT.mkdir(exist_ok=True)

sns.set_style("whitegrid")

# 中文字体设置：从系统中查找可用中文字体
import matplotlib.font_manager as fm
font_names = [f.name for f in fm.fontManager.ttflist]
chinese_candidates = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong',
                       'Noto Sans SC', 'Noto Serif SC', 'STXihei', 'STSong']
found_font = None
for fn in chinese_candidates:
    if fn in font_names:
        found_font = fn
        break
if found_font:
    print(f"   [字体] 使用: {found_font}")
    plt.rcParams['font.sans-serif'] = [found_font, 'DejaVu Sans']
    plt.rcParams['font.family'] = 'sans-serif'
else:
    print("   [字体] 警告: 未找到中文字体")
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

if __name__ == "__main__":
    # ========================== 1. 加载数据 ==========================
    print(">> 加载附件...")
    df1 = pd.read_excel(BASE / '附件1.xlsx')
    df2 = pd.read_excel(BASE / '附件2.xlsx', dtype={'单品编码': str})
    df3 = pd.read_excel(BASE / '附件3.xlsx', dtype={'单品编码': str})
    df4 = pd.read_excel(BASE / '附件4.xlsx')

    df1['单品编码'] = df1['单品编码'].astype(str).str.strip()
    df2['单品编码'] = df2['单品编码'].astype(str).str.strip()
    df3['单品编码'] = df3['单品编码'].astype(str).str.strip()

    print(f"   附件1(品类映射): {df1.shape}")
    print(f"   附件2(销售流水): {df2.shape}")
    print(f"   附件3(批发价格): {df3.shape}")
    print(f"   附件4(损耗率):   {df4.shape}")

    # ========================== 2. 数据清洗 & 合并 ==========================
    print("\n>> 数据清洗与合并...")

    # 销售日期转datetime
    df2['销售日期'] = pd.to_datetime(df2['销售日期'])

    # 合并品类信息
    df_sales = df2.merge(df1[['单品编码', '分类编码', '分类名称']], on='单品编码', how='left')
    orphan_codes = df_sales[df_sales['分类名称'].isna()]['单品编码'].unique()
    if len(orphan_codes) > 0:
        print(f"   警告: {len(orphan_codes)} 个单品在附件1中无分类: {orphan_codes[:10]}...")
        df_sales = df_sales.dropna(subset=['分类名称'])

    df_sales['年份'] = df_sales['销售日期'].dt.year
    df_sales['月份'] = df_sales['销售日期'].dt.month
    df_sales['日期'] = df_sales['销售日期'].dt.date  # for daily aggregation

    categories = sorted(df_sales['分类名称'].unique())
    print(f"   品类: {categories}")
    print(f"   清洗后记录数: {len(df_sales)}")

    # ========================== 3. 第一步：描述统计 ==========================
    print("\n" + "="*60)
    print("  第一步：描述统计与分布分析")
    print("="*60)

    # --- 3a. 品类级别 (按日聚合) ---
    print("\n>> 3a. 品类级别日销量统计...")
    cat_daily = df_sales.groupby(['分类名称', '日期'])['销量(千克)'].sum().reset_index()
    cat_daily.columns = ['品类', '日期', '日销量_kg']

    cat_stats = cat_daily.groupby('品类')['日销量_kg'].agg([
        'count', 'mean', 'std', 'min', 'max', 'median',
        lambda x: x.quantile(0.25),
        lambda x: x.quantile(0.75)
    ]).reset_index()
    cat_stats.columns = ['品类', '天数', '均值', '标准差', '最小值', '最大值', '中位数', 'Q1', 'Q3']
    cat_stats['变异系数'] = cat_stats['标准差'] / cat_stats['均值']
    cat_stats['IQR'] = cat_stats['Q3'] - cat_stats['Q1']
    cat_stats = cat_stats.round(2)
    cat_stats = cat_stats.sort_values('均值', ascending=False)
    print(cat_stats.to_string(index=False))
    cat_stats.to_excel(OUTPUT / '品类描述统计.xlsx', index=False)

    # --- 3b. 单品级别 (按日聚合) ---
    print("\n>> 3b. 单品级别日销量统计...")
    sku_names = df1[['单品编码', '单品名称']].drop_duplicates()
    daily_sku = df_sales.groupby(['单品编码', '日期'])['销量(千克)'].sum().reset_index()
    sku_stats = daily_sku.groupby('单品编码')['销量(千克)'].agg([
        'count', 'mean', 'std', 'min', 'max', 'median'
    ]).reset_index()
    sku_stats.columns = ['单品编码', '销售天数', '日均销量', '标准差', '最小日销量', '最大日销量', '中位数']
    sku_stats['变异系数'] = (sku_stats['标准差'] / sku_stats['日均销量']).round(2)
    sku_stats = sku_stats.merge(sku_names, on='单品编码', how='left')
    sku_stats = sku_stats.merge(df1[['单品编码', '分类名称']], on='单品编码', how='left')
    sku_stats = sku_stats.round(2)
    sku_stats = sku_stats.sort_values('日均销量', ascending=False)
    print(f"   单品数: {len(sku_stats)}")
    print(sku_stats.head(20).to_string(index=False))
    sku_stats.to_excel(OUTPUT / '单品描述统计.xlsx', index=False)

    # --- 3c. 畅销/平销/滞销 分类 ---
    print("\n>> 3c. 畅销-平销-滞销分类...")
    # 基于日均销量三分位数
    q1, q2 = sku_stats['日均销量'].quantile(0.33), sku_stats['日均销量'].quantile(0.66)
    print(f"   分界点: 滞销<={q1:.2f}, 平销<={q2:.2f}, 畅销>{q2:.2f}")
    sku_stats['销量等级'] = pd.cut(sku_stats['日均销量'],
                                   bins=[-np.inf, q1, q2, np.inf],
                                   labels=['滞销', '平销', '畅销'])
    print(sku_stats['销量等级'].value_counts())

    # 每个品类内畅销/平销/滞销分布
    level_by_cat = sku_stats.groupby(['分类名称', '销量等级']).size().unstack(fill_value=0)
    print("\n各品类畅销-平销-滞销单品数:")
    print(level_by_cat.to_string())
    level_by_cat.to_excel(OUTPUT / '销售量级分布.xlsx')

    # ========================== 4. 第一步：绘图 ==========================
    print("\n>> 绘图...")

    # --- 4a. 品类箱线图 ---
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_data = [cat_daily[cat_daily['品类'] == c]['日销量_kg'].values for c in categories]
    bp = ax.boxplot(plot_data, patch_artist=True, showfliers=False)
    ax.set_xticklabels(categories)
    colors = plt.cm.Set2(np.linspace(0, 1, len(categories)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax.set_title('各品类日销量分布(箱线图)', fontsize=14)
    ax.set_ylabel('日销量(千克)')
    ax.set_xlabel('品类')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    fig.savefig(OUTPUT / '品类箱线图.png', dpi=150)
    plt.close()
    print("   [OK] 品类箱线图")

    # --- 4b. 品类销量直方图 ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    for i, cat in enumerate(categories):
        data = cat_daily[cat_daily['品类'] == cat]['日销量_kg']
        axes[i].hist(data, bins=40, color=colors[i], edgecolor='white', alpha=0.8)
        axes[i].axvline(data.mean(), color='red', linestyle='--', linewidth=1.5, label=f'均值={data.mean():.1f}')
        axes[i].set_title(cat, fontsize=12)
        axes[i].set_xlabel('日销量(kg)')
        axes[i].set_ylabel('频次')
        axes[i].legend(fontsize=8)
    plt.suptitle('各品类日销量分布(直方图)', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '品类直方图.png', dpi=150)
    plt.close()
    print("   [OK] 品类直方图")

    # --- 4c. 品类时序趋势 (月均) ---
    cat_monthly = df_sales.groupby(['分类名称', '年份', '月份'])['销量(千克)'].sum().reset_index()
    cat_monthly['年月'] = cat_monthly['年份'].astype(str) + '-' + cat_monthly['月份'].astype(str).str.zfill(2)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, cat in enumerate(categories):
        data = cat_monthly[cat_monthly['分类名称'] == cat].copy()
        data = data.sort_values(['年份', '月份'])
        axes[i].plot(range(len(data)), data['销量(千克)'], color=colors[i], linewidth=1)
        axes[i].set_title(cat, fontsize=12)
        axes[i].set_ylabel('月销量(kg)')
        axes[i].set_xlabel('月份序号(2020-07 起)')
        # 标记每年7月
        for yr in [2020, 2021, 2022, 2023]:
            idx = data[(data['年份'] == yr) & (data['月份'] == 7)].index
            if len(idx) > 0:
                axes[i].axvline(x=data.index.get_loc(idx[0]), color='red', linestyle=':', alpha=0.5)
    plt.suptitle('各品类月销量时序趋势 (数据: 2020.07 ~ 2023.06)', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '品类时序趋势.png', dpi=150)
    plt.close()
    print("   [OK] 品类时序趋势")

    # --- 4d. 单品Top20 (日均销量) ---
    top20 = sku_stats.head(20)
    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(len(top20)), top20['日均销量'].values,
                   color=plt.cm.viridis(np.linspace(0.2, 0.9, 20)))
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20['单品名称'].values, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('日均销量(千克)')
    ax.set_title('单品日均销量 Top 20', fontsize=14)
    for bar, val in zip(bars, top20['日均销量'].values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}', va='center', fontsize=8)
    plt.tight_layout()
    fig.savefig(OUTPUT / '单品Top20.png', dpi=150)
    plt.close()
    print("   [OK] 单品Top20")

    # --- 4e. 单品销量分布直方图(对数) ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(sku_stats['日均销量'], bins=80, color='steelblue', edgecolor='white', alpha=0.8, log=True)
    ax.axvline(sku_stats['日均销量'].mean(), color='red', linestyle='--', label=f'均值={sku_stats["日均销量"].mean():.2f}')
    ax.axvline(sku_stats['日均销量'].median(), color='orange', linestyle='--', label=f'中位数={sku_stats["日均销量"].median():.2f}')
    ax.set_xlabel('日均销量(千克)')
    ax.set_ylabel('频次(对数)')
    ax.set_title('单品日均销量分布 (对数坐标)', fontsize=14)
    ax.legend()
    plt.tight_layout()
    fig.savefig(OUTPUT / '单品销量分布.png', dpi=150)
    plt.close()
    print("   [OK] 单品销量分布")

    # --- 4f. 畅销/滞销饼图 ---
    fig, ax = plt.subplots(figsize=(8, 6))
    level_counts = sku_stats['销量等级'].value_counts()
    ax.pie(level_counts.values, labels=level_counts.index, autopct='%1.1f%%',
           colors=['#2ecc71', '#f39c12', '#e74c3c'], startangle=90, explode=(0.02, 0.02, 0.02))
    ax.set_title('单品销量等级分布 (畅销/平销/滞销)', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '销量等级饼图.png', dpi=150)
    plt.close()
    print("   [OK] 销量等级饼图")

    # ========================== 5. 第二步：相关分析 ==========================
    print("\n" + "="*60)
    print("  第二步：相关分析")
    print("="*60)

    # --- 5a. 品类间相关系数 ---
    print("\n>> 5a. 品类间日销量相关系数...")

    # 构建品类日销量宽表
    cat_pivot = cat_daily.pivot_table(index='日期', columns='品类', values='日销量_kg', aggfunc='sum')
    cat_pivot = cat_pivot.dropna()

    corr = cat_pivot.corr(method='pearson')
    print(corr.round(3).to_string())

    # 热力图
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt='.3f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5,
                vmin=-1, vmax=1, cbar_kws={'shrink': 0.8}, ax=ax)
    ax.set_title('各品类日销量相关系数矩阵(热力图)', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '品类相关系数热力图.png', dpi=150)
    plt.close()
    print("   [OK] 品类相关系数热力图")
    corr.round(3).to_excel(OUTPUT / '品类相关系数矩阵.xlsx')

    # 聚类热力图
    fig, ax = plt.subplots(figsize=(10, 8))
    cg = sns.clustermap(corr, annot=True, fmt='.3f', cmap='RdBu_r',
                        center=0, vmin=-1, vmax=1, linewidths=0.5,
                        figsize=(10, 8))
    cg.fig.suptitle('品类相关系数聚类热力图', fontsize=14, y=1.02)
    cg.savefig(OUTPUT / '品类相关系数聚类热力图.png', dpi=150, bbox_inches='tight')
    plt.close('all')
    print("   [OK] 品类相关系数聚类热力图")

    # --- 5b. 单品关联规则分析 (天级共现) ---
    print("\n>> 5b. 单品关联规则分析 (天级共现)...")

    from collections import defaultdict
    from itertools import combinations

    # 按天聚合：同一天出现过的单品视为"共现"
    daily_items = df2.groupby(df2['销售日期'].dt.date)['单品编码'].apply(list)
    print(f"   共 {len(daily_items)} 天销售记录")

    co_occurrence = defaultdict(int)
    sku_day_counts = defaultdict(int)
    total_days = len(daily_items)

    for day, items in daily_items.items():
        unique_items = list(set(items))
        for sku in unique_items:
            sku_day_counts[sku] += 1
        for a, b in combinations(sorted(unique_items), 2):
            co_occurrence[(a, b)] += 1

    print(f"   参与分析的SKU: {len(sku_day_counts)}")

    rules = []
    for (a, b), ab_count in co_occurrence.items():
        support_ab = ab_count / total_days
        support_a = sku_day_counts[a] / total_days
        support_b = sku_day_counts[b] / total_days
        if support_a * support_b == 0:
            continue
        confidence_a2b = ab_count / sku_day_counts[a] if sku_day_counts[a] > 0 else 0
        confidence_b2a = ab_count / sku_day_counts[b] if sku_day_counts[b] > 0 else 0
        lift = support_ab / (support_a * support_b)
        rules.append({
            '单品A': a, '单品B': b,
            '共现天数': ab_count,
            'support': round(support_ab, 5),
            'confidence_A2B': round(confidence_a2b, 4),
            'confidence_B2A': round(confidence_b2a, 4),
            'lift': round(lift, 3)
        })

    rules_df = pd.DataFrame(rules)
    rules_df = rules_df.sort_values('lift', ascending=False)

    # 合并品类和单品名称
    rules_df = rules_df.merge(
        df1[['单品编码', '单品名称', '分类名称']].rename(columns={'单品名称': '单品A名称', '分类名称': '品类A'}),
        left_on='单品A', right_on='单品编码', how='left'
    ).drop(columns=['单品编码'])
    rules_df = rules_df.merge(
        df1[['单品编码', '单品名称', '分类名称']].rename(columns={'单品名称': '单品B名称', '分类名称': '品类B'}),
        left_on='单品B', right_on='单品编码', how='left'
    ).drop(columns=['单品编码'])

    # 筛选有意义的规则 lift > 1 且有足够天数
    meaningful = rules_df[(rules_df['lift'] > 1) & (rules_df['共现天数'] > 30)].head(200)
    print(f"\n   共 {len(rules_df)} 条关联规则, lift>1且共现>30天共 {len(meaningful)} 条")
    print(f"\n   Top 20 关联规则 (按lift降序):")
    if len(meaningful) > 0:
        print(meaningful[['单品A名称', '单品B名称', '品类A', '品类B', '共现天数', 'lift', 'support']].head(20).to_string(index=False))
        meaningful.to_excel(OUTPUT / '单品关联规则.xlsx', index=False)

        # 关联规则散点图
        fig, ax = plt.subplots(figsize=(10, 6))
        top_plot = meaningful.head(100)
        sc = ax.scatter(top_plot['support'], top_plot['lift'],
                        c=top_plot['confidence_A2B'], cmap='viridis', alpha=0.7, s=30)
        ax.set_xlabel('Support(支持度)', fontsize=12)
        ax.set_ylabel('Lift(提升度)', fontsize=12)
        ax.set_title('单品天级共现关联规则 - Support vs Lift', fontsize=14)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label('Confidence A->B', fontsize=10)
        plt.tight_layout()
        fig.savefig(OUTPUT / '关联规则散点图.png', dpi=150)
        plt.close()
        print("   [OK] 关联规则散点图")
    else:
        print("   >> 无满足条件的规则")
        pd.DataFrame({'备注': ['无满足条件的关联规则']}).to_excel(OUTPUT / '单品关联规则.xlsx', index=False)

    # --- 5c. 品类间Spearman秩相关 (补充) ---
    spearman_corr = cat_pivot.corr(method='spearman')
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(spearman_corr, dtype=bool), k=1)
    sns.heatmap(spearman_corr, mask=mask, annot=True, fmt='.3f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5,
                vmin=-1, vmax=1, cbar_kws={'shrink': 0.8}, ax=ax)
    ax.set_title('各品类日销量Spearman秩相关系数', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '品类Spearman热力图.png', dpi=150)
    plt.close()
    print("   [OK] 品类Spearman热力图")

    # --- 5d. 单品间销量数值Spearman相关 (补充: 弥补仅天级共现的不足) ---
    print("\n>> 5d. 单品间日销量Spearman相关系数...")

    top_skus = daily_sku.groupby('单品编码')['销量(千克)'].sum().nlargest(50).index
    sku_pivot = daily_sku[daily_sku['单品编码'].isin(top_skus)].pivot_table(
        index='日期', columns='单品编码', values='销量(千克)', aggfunc='sum'
    ).fillna(0)

    sku_corr = sku_pivot.corr(method='spearman')
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(sku_corr, cmap='RdBu_r', center=0, square=True, linewidths=0,
                vmin=-1, vmax=1, cbar_kws={'shrink': 0.6}, ax=ax,
                xticklabels=False, yticklabels=False)
    ax.set_title('Top50单品日销量Spearman相关系数 (仅数值相关)', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '单品Spearman热力图.png', dpi=150)
    plt.close()

    masked = sku_corr.where(np.triu(np.ones_like(sku_corr, dtype=bool), k=1))
    masked.index.name = 'idxA'
    masked.columns.name = 'idxB'
    stacked = masked.stack().reset_index()
    stacked.columns = ['单品A', '单品B', 'Spearman_r']
    sku_corr_long = stacked
    sku_corr_long = sku_corr_long.sort_values('Spearman_r', ascending=False)
    top_pairs = sku_corr_long.head(50)
    top_pairs = top_pairs.merge(
        df1[['单品编码', '单品名称', '分类名称']].rename(columns={'单品名称': '单品A名称', '分类名称': '品类A'}),
        left_on='单品A', right_on='单品编码', how='left'
    )
    top_pairs = top_pairs.drop(columns=['单品编码'], errors='ignore')
    top_pairs = top_pairs.merge(
        df1[['单品编码', '单品名称', '分类名称']].rename(columns={'单品名称': '单品B名称', '分类名称': '品类B'}),
        left_on='单品B', right_on='单品编码', how='left', suffixes=('', '_drop')
    )
    drop_cols = [c for c in top_pairs.columns if c.endswith('_drop')] + ['单品编码']
    top_pairs = top_pairs.drop(columns=[c for c in drop_cols if c in top_pairs.columns])
    print(f"   Top5 销量正相关单品对:")
    for _, r in top_pairs.head(5).iterrows():
        print(f"      {r['单品A名称']} <-> {r['单品B名称']}: r={r['Spearman_r']:.3f}")
    top_pairs.to_excel(OUTPUT / '单品Spearman相关.xlsx', index=False)
    print("   [OK] 单品Spearman相关")

    # ========================== 6. 汇总 ==========================
    print("\n" + "="*60)
    print("  分析完成！输出文件列表：")
    print("="*60)
    for f in sorted(OUTPUT.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"   {f.name} ({size_kb:.1f} KB)")
