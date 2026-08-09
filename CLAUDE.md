# CLAUDE.md — 排列三预测系统 (Claude Code 项目指令)

## 项目概述
这是一个排列三(P3)彩票预测系统，使用统计方法对开奖号码进行预测。
**最终结论：排列三接近真随机，不可预测。** 本项目是"不可预测性"的系统性证伪实验。
工作目录: `D:\ai\p3yc`

## 核心文件
- `pl3/predictor_v10.py` — **当前最优预测模型** (v10, BS CPT + v7频率融合)
- `pl3/v9_predict.py` — v10.1日常预测入口 (`python pl3/v9_predict.py`)
- `pl3/predictor_v8.py` — v8 单期BS CPT模型（备用基线）
- `pl3/predictor_v9.py` — v9纯BS CPT模型（已证伪，不如融合）
- `pl3/predictor_v7.py` — v7双窗口频率模型（备用基线）
- `pl3/predictor_v71.py` — v7.1遗漏值融合（已证伪，负效果）
- `pl3/bankroll.py` — 资金管理策略模块
- `pl3/backtest_v6.py` — 回测框架
- `pl3/backtest_final.py` — 公平对比回测
- `docs/research_findings.md` — 全面探索研究报告

## 长期追踪系统 (tracker.py)

### 数据表
- `prediction_log` — 预测记录（期号、数字、置信度、建议投注金额）
- `actual_log` — 实际执行记录（实际投注额、是否跟随建议、开奖结果、盈亏）
- `bankroll` — 资金流水（存入/支出/余额）

### 使用规则
1. **每次预测前**自动调用 `tracker.check_and_sync_before_predict()` 检查并同步数据
   - 从 https://data.17500.cn/pl3_asc.txt 拉最新数据
   - 对比本地txt和数据库，如有缺失自动追加
   - 网络超时重试3次，仍失败则回退到本地检查
2. 预测后调用 `tracker.add_prediction()` 记录建议，**保存返回的 pred_id**
3. **用户投注时**必须立即调用 `tracker.add_bankroll_transaction(issue, 'bet', -actual_bet, description)` 记录资金流水
4. **用户反馈操作**后调用 `tracker.add_actual()` 记录实际执行
   - 我建议"不投" → 你仍投了，记录实际金额，`followed_recommendation=0`
   - 我建议"投XX元" → 你没投或投了其他金额，记录实际金额，`followed_recommendation=0`
   - 完全一致才标记 `followed_recommendation=1`
5. **开奖后**调用 `tracker.auto_update_hit_result(execution_id, actual_number)` 补充命中结果
   - **必须使用 `auto_update_hit_result`，不要用 `update_hit_result`**（后者有SQL bug，profit计算错误）
6. **中奖后**必须调用 `tracker.add_bankroll_transaction(issue, 'win', reward, description)` 记录奖金
7. 调用 `tracker.print_tracking_summary()` 查看统计报告

### 重要提醒
- 排列三接近真随机，任何策略长期均为负期望
- v10组六命中率~19.0%，理论随机16.67%
- 组六复式6码成本40元，中奖173元，期望回报约79.7%
- **不建议长期大量投入**，仅作为娱乐参考
- 2026202已命中，中奖173元已计入 bankroll
- 当前正确余额为 **-14元** (2026203开奖前)
- 已修复 bankroll 缺失和 profit 计算 bug

## 追踪系统使用规范 (重要)

> 以下规范为防止 bankroll 数据缺失和 profit 计算错误的标准操作程序，必须严格遵守。

### 1. 每次预测的完整流程

```
Step 1: 预测前同步数据
  from pl3.tracker import check_and_sync_before_predict
  check_and_sync_before_predict()

Step 2: 执行预测并记录建议
  - 调用预测模型获取6码、置信度等
  - pred_id = tracker.add_prediction(issue, nums, confidence, group_six_rate, group_three_rate, bet_recommendation, bet_amount, model_version)
  - 保存返回的 pred_id 用于后续关联

Step 3: 记录资金流水 (必须！每笔投注都要记录)
  - 投注时: tracker.add_bankroll_transaction(issue, 'bet', -actual_bet, description)
  - 存入时: tracker.add_bankroll_transaction(issue, 'deposit', +amount, description)
  - 中奖时: tracker.add_bankroll_transaction(issue, 'win', +reward, description)

Step 4: 记录用户实际投注
  - tracker.add_actual(pred_id, issue, actual_bet, followed_recommendation, user_note, ...)
  - followed_recommendation=1 表示完全跟随建议金额，0表示未跟随

Step 5: 开奖后更新结果
  - tracker.auto_update_hit_result(execution_id, actual_number)
  - 注意: 必须用 auto_update_hit_result，不要用 update_hit_result（有SQL bug）
```

### 2. 关键注意事项 (CRITICAL)

- **bankroll 必须与 actual_log 同步**: 每次 add_actual 后立即调用 add_bankroll_transaction
- **bankroll 余额自动计算**: add_bankroll_transaction 内部自动计算累计余额，不要手动计算
- **使用 auto_update_hit_result 而非 update_hit_result**: 前者正确计算 profit，后者有SQL bug
- **2026202 的开奖号是 961** (已修复)
- **每次预测建议金额写入 bet_amount 字段**, 用于与 actual_bet 对比

### 3. 验证脚本

每次重要操作后运行以下验证确认数据一致性：

```python
python -c "
from pl3.tracker import get_tracking_summary, print_tracking_summary
print_tracking_summary()
# 验证: bankroll余额应该等于 actual_log的盈亏
summary = get_tracking_summary()
expected_balance = summary['total_reward'] - summary['total_bet']
print(f'验证: 盈亏 {summary[\"total_profit\"]:.0f} vs 期望 {expected_balance:.0f}')
assert abs(summary['total_profit'] - expected_balance) < 0.01, '数据不一致!'
"
```

### 4. 当前状态 (截至 2026-08-01)

- 已修复 bankroll 缺失和 profit 计算 bug
- 2026202 已命中，中奖173元已计入 bankroll
- 当前正确余额: **-14元** (2026203开奖前)
- 总预测次数、总执行次数等请运行 `print_tracking_summary()` 查看

## 预测指令格式
当用户要求"预测下一期"时：

### 必须执行步骤：
1. 调用 `python pl3/v9_predict.py` 获取预测结果
2. 如果报错（数据不足），回退到 `predict_next_from_text_file('pl3开奖历史.txt')` from `pl3.predictor_v7`
3. 输出预测的6个数字、置信度、CPT样本密度
4. **评估是否值得投注**（见下方规则）

### 输出格式示例：
```
【v10预测】
最新已开奖: 2026194  [701]
预测期号:   2026195

预测6码: [3, 8, 7, 1, 0, 4]
置信度:   3.0593 (高/中/低)
CPT样本:  12 (双期模式)

【投注建议】
推荐策略: 组六复式6码
建议金额: 1倍 (40元)
理由: 信号中等，建议常规投注
```

## 投注策略规则 (基于bankroll.py回测)

### 策略选择
- **推荐策略**: E (连败保护+置信度) — 7617期亏损最小(-65.5%)

### v10.1置信度分级（2026-07-28 深度回测更新）

1. **CPT样本 >= 25 且 置信度 >= 1.2**: 强信号 → 投1倍(40元)
2. **CPT样本 15-24 且 置信度 >= 1.2**: 中信号 → 投0.5倍(20元)
3. **置信度 >= 3.0 但 CPT样本 < 25**: 弱信号 → 投0.5倍(20元)或观望
4. **CPT样本 >= 15**: 低信号 → 投0.5倍(20元)娱乐
5. **CPT样本 < 15**: 极低 → 不投
6. **连续未命中 >= 3期**: 减半投注
7. **连续未命中 >= 5期**: 暂停1-2期
8. **连续命中 >= 2期**: 可加倍投注

### 重要提醒（每次预测必须包含）
- 排列三接近真随机，任何策略长期均为负期望
- v10组六命中率~19.0%，理论随机16.67%
- 组六复式6码成本40元，中奖173元，期望回报约79.7%
- **不建议长期大量投入**，仅作为娱乐参考

## 关键数据参考（修正后 — 严格walk-forward, 修复off-by-one后）
- v7(20x0.5+50加权): 组六~17.9%
- v9纯BS CPT(默认warmup=1000): 组六~16.3%
- **v10 (CPT+v7融合, alpha=0.4, warmup=1000)**: 组六~16.3%
- 理论随机: 组六16.67%
- 所有模型命中率均不显著高于随机，排列三不可预测性已证明

## 回测结论（2026-08-09 更新 — 修正off-by-one后）
- ⚠️ **重要发现：回测存在off-by-one错误**，之前报告的19.6%命中率是虚高的
  - `backtest_v10.py` 中 `actual = all_draws[i]` 应为 `actual = all_draws[i+1]`
  - 修正后真实命中率全历史~16.3%，与随机16.67%无显著差异
- 已证伪方向：6码扩7码（命中率大涨但ROI不变）、OE CPT（不如随机）、
  二次排序（差一位均匀分布无法修复）、自适应模型选择、遗漏值融合
- **结论：任何策略长期均为负期望，排列三不可预测**
- warmup调优和模型融合只是让亏损从-26%降到-15%，无法转正

## 注意事项
- 预测时优先使用 `python pl3/v9_predict.py`（实际调用v10融合模型）
- 数据文件编码为UTF-8
- 开奖数据格式: `期号 日期 百位 十位 个位 销量 奖池 ...`
- v10的CPT使用全文件所有有效开奖构建（不限年度），融合v7频率做tiebreaker
- **所有迭代预测脚本的默认 warmup 已统一改为 1000**（v9/v10/v11/v11_v2/v12/v13_1/oe）
- 不要建议用户加大投注额超过其承受能力

## Python 调用提示
- 所有 Python 脚本均使用 `python` 命令调用，不要使用 `python3`
