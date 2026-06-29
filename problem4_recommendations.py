import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE = Path(__file__).parent if '__file__' in dir() else Path.cwd()
OUTPUT = BASE / 'output_4'
OUTPUT.mkdir(exist_ok=True)

import matplotlib.font_manager as fm
font_names_set = [f.name for f in fm.fontManager.ttflist]
for fn in ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong', 'Noto Sans SC']:
    if fn in font_names_set:
        plt.rcParams['font.sans-serif'] = [fn, 'DejaVu Sans']
        plt.rcParams['font.family'] = 'sans-serif'
        print(f"[字体] {fn}")
        break
plt.rcParams['axes.unicode_minus'] = False

if __name__ == "__main__":
    print("=" * 60)
    print("  问题4：建议采集的额外数据及分析")
    print("=" * 60)

    # ========================== 1. 加载已有数据做支撑论证 ==========================
    df2 = pd.read_excel(BASE / '附件2.xlsx', dtype={'单品编码': str})
    df2['销售日期'] = pd.to_datetime(df2['销售日期'])
    df2['星期'] = df2['销售日期'].dt.dayofweek
    df2['月份'] = df2['销售日期'].dt.month

    # 周末/工作日销量差异
    weekend_map = {5: '周六', 6: '周日'}
    is_weekend = df2['星期'].isin([5, 6])
    daily_total = df2.groupby([df2['销售日期'].dt.date, is_weekend])['销量(千克)'].sum().reset_index()
    daily_total.columns = ['日期', '是否周末', '日销量']

    avg_wd = daily_total[~daily_total['是否周末']]['日销量'].mean()
    avg_we = daily_total[daily_total['是否周末']]['日销量'].mean()
    ratio_we = (avg_we / avg_wd - 1) * 100
    print(f"\n   工作日日均销量: {avg_wd:.1f} kg")
    print(f"   周末日均销量:   {avg_we:.1f} kg ({ratio_we:+.1f}%)")

    # 月度销量差异
    monthly = df2.groupby('月份')['销量(千克)'].sum()
    peak_month = monthly.idxmax()
    valley_month = monthly.idxmin()
    print(f"   月销量峰值: {peak_month}月 ({monthly[peak_month]:,.0f} kg)")
    print(f"   月销量低谷: {valley_month}月 ({monthly[valley_month]:,.0f} kg)")
    print(f"   峰值/低谷比: {monthly[peak_month]/monthly[valley_month]:.2f}")

    # ========================== 2. 推荐数据清单 ==========================
    recommendations = [
        {
            '序号': 1, '数据名称': '天气数据（温度、降水、日照）',
            '采集方式': '对接气象局API或第三方天气数据服务',
            '影响机制': '温度直接影响蔬菜保鲜和客流量。高温加速叶菜蔫萎，降低顾客购买意愿；雨天减少到店人数。',
            '对问题1的帮助': '分离天气因素对销量的影响，更准确地识别品类间内生关联',
            '对问题2的帮助': '作为外生变量加入预测模型(SARIMAX/LSTM)，提高销量预测精度',
            '对问题3的帮助': '单品级预测中加入天气修正因子，优化不同天气下的补货策略',
            '优先级': '高'
        },
        {
            '序号': 2, '数据名称': '节假日与促销日历',
            '采集方式': '内部运营日历 + 公开节日安排',
            '影响机制': '节假日前蔬菜需求上升（家庭聚餐）；促销活动会显著改变需求弹性，影响实际售价。',
            '对问题1的帮助': '剔除节假日异常波动后，品类间相关性更稳定',
            '对问题2的帮助': '周末/节假日效应可解释 MAPE 偏高的30-40%偏差；作为哑变量加入HW模型',
            '对问题3的帮助': '节假日单品需求结构变化（如火锅食材需求上升），指导单品选择',
            '优先级': '高'
        },
        {
            '序号': 3, '数据名称': '竞品超市价格数据',
            '采集方式': '定期线上/线下采集周边商超蔬菜售价',
            '影响机制': '蔬菜属高频消费品，价格敏感度高。竞品降价会分流客源，影响本店销量。',
            '对问题1的帮助': '解释部分品类销量异常波动的原因',
            '对问题2的帮助': '价格弹性模型中引入竞品价格作为交叉弹性因子，更准确估计最优加成率',
            '对问题3的帮助': '单品定价时参考竞品价格区间，避免定价过高导致需求转移',
            '优先级': '中'
        },
        {
            '序号': 4, '数据名称': '顾客流量（时段级）',
            '采集方式': '门店入口红外/摄像头计数，或POS交易笔数',
            '影响机制': '客流量是销量的上游驱动变量。客流量×转化率×客单价 = 销量。',
            '对问题1的帮助': '区分"客流驱动型"和"需求驱动型"品类，优化品类关联分析',
            '对问题2的帮助': '用客流量预测销量比纯时序模型更稳定（避免仅依赖自回归）',
            '对问题3的帮助': '高峰客流时段对应的高频购买单品优先补货',
            '优先级': '中'
        },
        {
            '序号': 5, '数据名称': '蔬菜新鲜度/品相评分',
            '采集方式': '每日上架前由店员按1-5分标准打分记录',
            '影响机制': '品相直接影响消费者购买决策。同品类中品相好的单品可以更高溢价出售。',
            '对问题1的帮助': '品相评分可解释单品间销量差异的一部分',
            '对问题2的帮助': '品相=5时可采用更高加成率；品相=2时需降价促销。实现动态定价',
            '对问题3的帮助': '品相不佳的单品应从候选列表中剔除，或降价销售',
            '优先级': '中'
        },
        {
            '序号': 6, '数据名称': '实时库存与货架空置时间',
            '采集方式': '电子价签/扫码出入库系统 + IoT货架传感器',
            '影响机制': '缺货导致销售机会损失；过度陈列造成损耗。需精确追踪在架库存。',
            '对问题1的帮助': '修正显性库存对消费者行为的影响（空架效应）',
            '对问题2的帮助': '补货模型中引入库存约束，避免"预测准但补不到货"',
            '对问题3的帮助': '实时库存数据使最小陈列量约束的实施成为可能',
            '优先级': '高'
        },
        {
            '序号': 7, '数据名称': '蔬菜产地与物流时间数据',
            '采集方式': '供应链管理系统追溯记录',
            '影响机制': '不同产地品质差异大，物流时间长则保鲜期缩短。4-10月本地菜供应丰富。',
            '对问题1的帮助': '解释季节性供应变化对品类的结构性影响',
            '对问题2的帮助': '供应季节变化可纳入年度季节性建模',
            '对问题3的帮助': '根据产地供应可用性动态调整候选单品列表',
            '优先级': '低'
        },
        {
            '序号': 8, '数据名称': '消费者会员画像（年龄/家庭规模/偏好）',
            '采集方式': '会员卡消费记录 + 匿名化标签',
            '影响机制': '不同人群蔬菜偏好差异大（老年人买叶菜多，年轻人买即食沙拉蔬菜）。',
            '对问题1的帮助': '解释品类之间的替代/互补关系的人群基础',
            '对问题2的帮助': '会员结构变化可解释需求趋势变化，用于中长期预测',
            '对问题3的帮助': '结合社区会员画像精准选品，提高单品命中率',
            '优先级': '低'
        },
    ]

    rec_df = pd.DataFrame(recommendations)

    print("\n" + "=" * 60)
    print("  推荐采集数据汇总")
    print("=" * 60)
    for _, row in rec_df.iterrows():
        print(f"\n  [{row['优先级']}优先级] {row['序号']}. {row['数据名称']}")
        print(f"     采集方式: {row['采集方式']}")
        print(f"     影响机制: {row['影响机制']}")

    # ========================== 3. 可视化 ==========================

    # 3a. 推荐数据优先级分布
    fig, ax = plt.subplots(figsize=(10, 6))
    priority_order = ['高', '中', '低']
    colors_p = ['#e74c3c', '#f39c12', '#3498db']
    counts = [len(rec_df[rec_df['优先级'] == p]) for p in priority_order]
    ax.bar(priority_order, counts, color=colors_p, edgecolor='white')
    for i, c in enumerate(counts):
        ax.text(i, c + 0.05, str(c), ha='center', fontsize=14, fontweight='bold')
    ax.set_title('推荐采集数据优先级分布', fontsize=14)
    ax.set_ylabel('建议数量')
    plt.tight_layout()
    fig.savefig(OUTPUT / '数据优先级分布.png', dpi=150)
    plt.close()

    # 3b. 周末vs工作日销量对比
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    dow_avg = df2.groupby('星期')['销量(千克)'].sum()
    dow_labels = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    ax1.bar(dow_labels, dow_avg.values, color=['gray'] * 5 + ['coral'] * 2, edgecolor='white')
    ax1.set_title('一周各天总销量分布 (2020.07-2023.06)'); ax1.set_ylabel('总销量(kg)')
    for i, v in enumerate(dow_avg.values):
        ax1.text(i, v + 1000, f'{v:,.0f}', ha='center', fontsize=7)

    mo_total = df2.groupby('月份')['销量(千克)'].sum()
    ax2.bar(range(1, 13), mo_total.values, color='steelblue', edgecolor='white')
    ax2.set_title('各月总销量分布'); ax2.set_xlabel('月份'); ax2.set_ylabel('总销量(kg)')
    ax2.set_xticks(range(1, 13))
    for i, v in enumerate(mo_total.values):
        ax2.text(i + 1, v + 1000, f'{v/1e4:.1f}万', ha='center', fontsize=7)
    plt.suptitle('销量时间模式 (论证需采集节假日与天气数据)', fontsize=14)
    plt.tight_layout()
    fig.savefig(OUTPUT / '销量时间模式.png', dpi=150)
    plt.close()

    # 3c. 综合影响力雷达图（定性）
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    questions = ['问题1\n关联分析', '问题2\n需求预测', '问题3\n单品优化', '采集\n可行性']

    importances = {
        '天气数据': [3, 5, 4, 5],
        '节假日/促销': [4, 5, 4, 5],
        '实时库存': [3, 4, 5, 3],
        '竞品价格': [2, 4, 4, 3],
        '客流量': [3, 4, 3, 4],
        '新鲜度评分': [3, 4, 4, 2],
    }
    angles = np.linspace(0, 2 * np.pi, len(questions), endpoint=False).tolist()
    angles += angles[:1]

    for name, vals in importances.items():
        values = vals + vals[:1]
        ax.plot(angles, values, 'o-', linewidth=1.5, label=name)
        ax.fill(angles, values, alpha=0.1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(questions, fontsize=10)
    ax.set_ylim(0, 6)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_title('额外数据对各问题的帮助程度评分(1-5)', fontsize=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=8)
    plt.tight_layout()
    fig.savefig(OUTPUT / '数据影响力雷达图.png', dpi=150)
    plt.close()

    # ========================== 4. 输出 ==========================
    rec_df.to_excel(OUTPUT / '推荐采集数据清单.xlsx', index=False)

    # 问题4论证要点文档
    with open(OUTPUT / '问题4分析论证.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("问题4: 建议采集的额外数据及其作用\n")
        f.write("=" * 60 + "\n\n")
        f.write("一、数据论证基础\n")
        f.write(f"  已有数据中:\n")
        f.write(f"  - 周末销量比工作日高 {ratio_we:.1f}%，说明节假日/周末因素影响显著\n")
        f.write(f"  - 月度销量峰值({peak_month}月)与低谷({valley_month}月)比值达 {monthly[peak_month]/monthly[valley_month]:.2f}\n")
        f.write(f"  - MAPE 在部分品类高达37%，说明模型缺少重要外生变量\n\n")
        f.write("二、核心建议\n")
        for _, row in rec_df.iterrows():
            f.write(f"\n  [{row['优先级']}] {row['序号']}. {row['数据名称']}\n")
            f.write(f"      采集方式: {row['采集方式']}\n")
            f.write(f"      影响机制: {row['影响机制']}\n")
            f.write(f"      对问题1: {row['对问题1的帮助']}\n")
            f.write(f"      对问题2: {row['对问题2的帮助']}\n")
            f.write(f"      对问题3: {row['对问题3的帮助']}\n")

    print("\n" + "=" * 60)
    print("  问题4 完成!")
    print("=" * 60)
    for f in sorted(OUTPUT.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"   {f.name} ({size_kb:.1f} KB)")
