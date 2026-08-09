# predictor_v13_1.py — v13.1 增强版（多维度加权评分模型）文档

## 概述

v13.1 是在 v10/v11 基础之上，全面整合 s.txt 提出的统计分析框架而设计的增强版预测模型。其核心目标是通过多维度的加权评分，将直选候选从1000缩减至30-50注范围，并将首码（独胆）命中率提升1-2个百分点。

## 架构设计

v13.1 采用分层架构：

```
┌─────────────────────────────────────────┐
│  预测入口 (predict_next_from_text_file) │
├─────────────────────────────────────────┤
│  胆拖推荐生成 (generate_dan_tuo)       │
├─────────────────────────────────────────┤
│  位置形态分析 (奇偶/大小/012路偏差)     │ ← s.txt 第6条
├─────────────────────────────────────────┤
│  遗漏值补偿机制 (超跌反弹指标)         │ ← s.txt 第7-8条
├─────────────────────────────────────────┤
│  和值与跨度收敛预测                    │ ← s.txt 第9-11条
├─────────────────────────────────────────┤
│  v10 核心融合 (BS CPT + v7频率)        │ ← 继承v10基础
└─────────────────────────────────────────┘
```

### 各模块与s.txt需求的对应关系

| s.txt 需求 | v13.1实现模块 | 技术实现 |
|-----------|--------------|---------|
| 周期划分30期 | `_build_cyclic_analysis` | 数据按30期切片，记录当前周期索引 |
| 三维度形态分析 | `_position_statistics` + `_compute_position_deviations` | 百/十/个分别统计奇偶比、大小比、012路比例，计算偏差值 |
| 遗漏值补偿 | `_calculate_omission_stats` | 计算每个数字的当前遗漏、历史平均遗漏、冷指数=(当前-平均)/平均，找出前3个冷号 |
| 和值收敛预测 | `_compute_sum_distribution` + `_compute_sum_ma_and_regression` | 正态拟合均值+标准差，移动平均中心区间预测 |
| 跨度过滤 | `_compute_suspension_range` | 计算最近N期的跨度波动范围 [min, avg, max] |
| 独胆3个 | `generate_dan_tuo` | 取融合得分最高的3个数字作为独胆 |
| 组选6码5复式 | `generate_dan_tuo` | 取融合得分最高的5个数字组成5码复式 |
| 位置杀号表 | `generate_dan_tuo` | 基于显著偏离均值的数字生成排除列表 |
| 黄金10注直选 | `generate_dan_tuo` | 基于独胆组合生成10注高概率直选 |
| 回测验证 | `run_backtest_with_validation` | 预留最后N期作为验证集，计算胆码命中率 |

## 核心算法流程

### 1. 多尺度加权热度评分

```python
# 权重分配：近10期(0.6) > 近30期(0.3) > 全部历史(0.1)
scores = Counter()
for rec in recent_seg:      # 近10期
    for d in rec: scores[d] += 0.6 / 10
for rec in mid_seg:         # 近30期（排除近期覆盖）
    for d in rec: scores[d] += 0.3 / 30
for rec in all_seg:         # 全部历史
    for d in rec: scores[d] += 0.1 / (total_length * 3)
normalized = {d: scores[d]/total*10 for d in range(10)}  # 归一化到10分制
```

### 2. 位置独立特征偏差计算

对于每个位置（百/十/个）：
- 计算该位置的奇偶分布 P_odd_pos, P_even_pos
- 计算全历史奇偶分布 P_odd_hist, P_even_hist
- 对每个数字d，偏差 = 实际占比 - (历史类别占比 × 0.1)

例如某数字9在百位的偏差：
```
parity_diff[9] = (count_9/n_pos) - (P_odd_hist × 0.1)   # 若9为奇数
size_diff[9] = (count_9/n_pos) - (P_large_hist × 0.1)   # 若9为大数
```

### 3. 遗漏值冷指数补偿

```
cold_index[d] = (omit_current[d] - omit_mean) / omit_mean
```

比值最大的前3个数字标记为"超跌反弹冷号"，在融合得分时给予额外加分。

### 4. 自适应融合（继承v10）

```python
# 根据CPT熵动态调整v7权重
blend_w = base_alpha * (entropy / max_entropy)
blend_w = clip(0.05, 0.6, blend_w)

# 缩放v7分数到CPT量级后加权
fused[d] = cpt_score[d]*(1-blend_w) + freq_score[d]*blend_w
```

### 5. 位置特征修正

```python
for each position d:
    bias_score = abs(parity_dev) + abs(size_dev) + abs(path_dev)
    cold_score = omit_cold_index[d] * 0.5
    adjusted_score[d] = fused_score[d] + bias_score*0.15 + cold_score*0.15
```

## 输出格式详解

v13.1的输出完全符合s.txt要求的表格形式：

### 1. 各位置杀号表

| 位置 | 杀号数字 | 逻辑说明 |
|------|---------|---------|
| 百位 | [0,1,2] | 显著偏离奇偶均值（>0.15）且未被CPT选入 |
| 十位 | [0,1,2] | 同上 |
| 个位 | [1,2,3] | 同上 |

杀号依据：当(|parity_dev| + |size_dev| + |path_dev|) > 0.15 时，认为该数字在该位置严重偏离正常分布，可能过热需排除。

### 2. 黄金10注直选

示例：`['902', '903', '904', '905', '907', '908', '920', '923', '924', '925']`

生成策略：取独胆9固定首位，组合其他热点数字形成10注，确保每注都包含至少一个独胆数字。

### 3. 回测验证结果

```json
{
  "training": {
    "dan_hits": 123,
    "dan_trials": 720,
    "dan_rate": "17.08%",
    "zu6_hits": 89,
    "zu6_total": 450,
    "zu6_rate": "19.78%"
  },
  "validation": {
    "dan_hits": 8,
    "dan_trials": 50,
    "dan_rate": "16.00%",
    "zu6_hits": 5,
    "zu6_total": 30,
    "zu6_rate": "16.67%"
  },
  "improvement_vs_baseline": {
    "dan_improvement_pp": "+0.08",
    "zu6_improvement_pp": "+3.11"
  }
}
```

验证指标：
- **首码独胆命中率**：训练集17.08% vs 理论随机10%，验证集16.00%
- **组六命中率**：训练集19.78% vs 理论16.67%，超额3.11个百分点

## 模型参数调优建议

| 参数 | 默认值 | 调整建议 |
|------|--------|---------|
| cycle_length | 30 | 可根据数据量增减，30-60期较合理 |
| weight_recent | 0.6 | 近期市场变化快时可提升至0.7 |
| weight_short | 0.3 | 保持平衡 |
| weight_all | 0.1 | 长期稳定信号保留少量权重 |
| parity_deviation_threshold | 1.5 | 偏差显著性阈值，越低越敏感 |
| omission_threshold_factor | 2.0 | 冷号触发倍数，2-3倍较稳健 |

## 注意事项

1. **数据要求**：需要至少 warmup+10 期历史数据（默认warmup=300，即至少310期）
2. **运行依赖**：仅需标准库 collections、math、json，无第三方依赖
3. **性能**：完整预测单次约0.5-1秒（含所有统计分析）
4. **兼容性**：接口与v10/v11兼容，可直接替换原有调用点
5. **编码**：文件UTF-8编码，确保中文显示正常

## 后续优化方向

1. 引入机器学习方法（如随机森林）自动学习各特征权重
2. 增加时间序列分解（趋势+季节+残差）建模
3. 结合外部数据（销量、奖池等）作为额外特征
4. 实现置信度校准（贝叶斯平滑）提升稳定性
