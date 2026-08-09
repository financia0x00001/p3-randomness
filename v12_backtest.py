#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v12_backtest.py — Comprehensive comparison of v10, v11, and v12 models

Runs backtests and saves results to v12_backtest_results.json
"""

import sys
import json
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'pl3'))

import predictor_v10 as v10_mod
import predictor_v11 as v11_mod
import predictor_v12 as v12_mod


def parse_line(line):
    parts = line.strip().split()
    if len(parts) >= 5:
        try:
            return [int(parts[2]), int(parts[3]), int(parts[4])]
        except ValueError:
            return None
    return None


def load_lines(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.readlines()


def classify_type(digits):
    c = __import__('collections').Counter(digits)
    counts = sorted(c.values(), reverse=True)
    if counts[0] == 3:
        return 'baozi'
    elif counts[0] == 2:
        return 'zu3'
    else:
        return 'zu6'


def run_zu6_backtest_v10(lines, start_idx=100):
    """Backtest for v10."""
    all_draws = [parse_line(l) for l in lines if parse_line(l)]
    warmup = v10_mod.CURRENT_PARAMS['warmup']
    fb_thresh = v10_mod.CURRENT_PARAMS['fallback_threshold']
    cpt_data = v10_mod._build_cpt(all_draws, warmup, fb_thresh)

    zu6_hit = 0; zu6_total = 0; hit_dist = {0:0, 1:0, 2:0, 3:0}; success_details = []
    for i in range(start_idx, len(all_draws) - 1):
        result = v10_mod.predict_6nums(all_draws, cpt_data, i)
        actual = all_draws[i]; ctype = classify_type(actual)
        matched = len(set(actual) & result['top6'])
        hit_dist[matched] = hit_dist.get(matched, 0) + 1
        if ctype == 'zu6':
            zu6_total += 1
            full = set(actual).issubset(result['top6'])
            if full: zu6_hit += 1
            success_details.append({'all_matched': full, 'success_score': result.get('confidence', 0),
                                   'entropy': result.get('entropy', 0), 'sample_count': result.get('sample_count', 0)})
    return {'zu6': {'hit': zu6_hit, 'total': zu6_total, 'rate': zu6_hit/zu6_total*100 if zu6_total else 0},
            'hit_dist': hit_dist, 'success_details': success_details}


def run_zu6_backtest_v11(lines, start_idx=100):
    """Backtest for v11."""
    all_draws = [parse_line(l) for l in lines if parse_line(l)]
    warmup = v11_mod.CURRENT_PARAMS['warmup']
    fb_thresh = v11_mod.CURRENT_PARAMS['fallback_threshold']
    cpt_data = v11_mod._build_cpt(all_draws, warmup, fb_thresh)

    zu6_hit = 0; zu6_total = 0; hit_dist = {0:0, 1:0, 2:0, 3:0}; success_details = []
    for i in range(start_idx, len(all_draws) - 1):
        result = v11_mod.predict_6nums(all_draws, cpt_data, i)
        actual = all_draws[i]; ctype = classify_type(actual)
        matched = len(set(actual) & result['top6'])
        hit_dist[matched] = hit_dist.get(matched, 0) + 1
        if ctype == 'zu6':
            zu6_total += 1
            full = set(actual).issubset(result['top6'])
            if full: zu6_hit += 1
            success_details.append({'all_matched': full, 'success_score': result.get('consistency_score', 0),
                                   'entropy': result.get('entropy', 0), 'sample_count': result.get('sample_count', 0),
                                   'overlap': result.get('overlap_score', 0), 'consistency': result.get('consistency_score', 0)})
    return {'zu6': {'hit': zu6_hit, 'total': zu6_total, 'rate': zu6_hit/zu6_total*100 if zu6_total else 0},
            'hit_dist': hit_dist, 'success_details': success_details}


def run_zu6_backtest_v12(lines, start_idx=100):
    """Backtest for v12."""
    all_draws = [parse_line(l) for l in lines if parse_line(l)]
    warmup = v12_mod.CURRENT_PARAMS['warmup']
    fb_thresh = v12_mod.CURRENT_PARAMS['fallback_threshold']
    cpt_data = v12_mod._build_cpt(all_draws, warmup, fb_thresh)

    zu6_hit = 0; zu6_total = 0; hit_dist = {0:0, 1:0, 2:0, 3:0}; success_details = []
    for i in range(start_idx, len(all_draws) - 1):
        result = v12_mod.predict_6nums(all_draws, cpt_data, i)
        actual = all_draws[i]; ctype = classify_type(actual)
        matched = len(set(actual) & result['top6'])
        hit_dist[matched] = hit_dist.get(matched, 0) + 1
        if ctype == 'zu6':
            zu6_total += 1
            full = set(actual).issubset(result['top6'])
            if full: zu6_hit += 1
            success_details.append({'all_matched': full, 'success_score': result.get('success_score', 0),
                                   'entropy': result.get('entropy', 0), 'sample_count': result.get('sample_count', 0),
                                   'overlap': result.get('overlap_score', 0), 'consistency': result.get('consistency_score', 0)})
    return {'zu6': {'hit': zu6_hit, 'total': zu6_total, 'rate': zu6_hit/zu6_total*100 if zu6_total else 0},
            'hit_dist': hit_dist, 'success_details': success_details}


def run_roi_simulation(lines, model_name, bet_cost=40, reward=173, start_idx=100):
    """ROI simulation for a given model."""
    all_draws = [parse_line(l) for l in lines if parse_line(l)]
    warmup = 300
    if model_name == 'v10':
        cpt_data = v10_mod._build_cpt(all_draws, warmup, v10_mod.CURRENT_PARAMS['fallback_threshold'])
        pred = lambda d, cd, i: v10_mod.predict_6nums(d, cd, i)
    elif model_name == 'v11':
        cpt_data = v11_mod._build_cpt(all_draws, warmup, v11_mod.CURRENT_PARAMS['fallback_threshold'])
        pred = lambda d, cd, i: v11_mod.predict_6nums(d, cd, i)
    elif model_name == 'v12':
        cpt_data = v12_mod._build_cpt(all_draws, warmup, v12_mod.CURRENT_PARAMS['fallback_threshold'])
        pred = lambda d, cd, i: v12_mod.predict_6nums(d, cd, i)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    total_invest = 0; total_reward = 0; daily_pnl = []
    for i in range(start_idx, len(all_draws) - 1):
        result = pred(all_draws, cpt_data, i)
        actual = all_draws[i]; ctype = classify_type(actual)
        if ctype == 'zu6':
            total_invest += bet_cost
            if set(actual).issubset(result['top6']):
                total_reward += reward; pnl = reward - bet_cost
            else:
                pnl = -bet_cost
            daily_pnl.append(pnl)
    roi = (total_reward - total_invest) / total_invest * 100 if total_invest > 0 else 0
    sharpe = 0.0
    if len(daily_pnl) > 1:
        mean_pnl = sum(daily_pnl) / len(daily_pnl)
        var = sum((x - mean_pnl)**2 for x in daily_pnl) / (len(daily_pnl) - 1)
        std = var**0.5
        if std > 0: sharpe = mean_pnl / std * (245**0.5)
    return {'total_invest': total_invest, 'total_reward': total_reward, 'profit': total_reward - total_invest,
            'roi': roi, 'sharpe': sharpe, 'total_bets': len(daily_pnl), 'total_wins': sum(1 for p in daily_pnl if p > 0)}


def analyze_success_scores(success_details):
    """Analyze hit rates at different success score thresholds."""
    bins = {'low': {'total':0,'hits':0}, 'medium': {'total':0,'hits':0}, 'high': {'total':0,'hits':0}, 'very_high': {'total':0,'hits':0}}
    for d in success_details:
        s = d.get('success_score', 0)
        label = 'low' if s < 0.5 else ('medium' if s < 0.7 else ('high' if s < 0.85 else 'very_high'))
        bins[label]['total'] += 1
        if d['all_matched']: bins[label]['hits'] += 1

    bin_results = {}
    for label, data in bins.items():
        rate = data['hits']/data['total']*100 if data['total'] > 0 else 0
        bin_results[label] = {'total': data['total'], 'hits': data['hits'], 'rate': round(rate, 2)}

    cumul = {}
    for thresh in [0.3, 0.5, 0.7, 0.8]:
        total = sum(1 for d in success_details if d.get('success_score', 0) >= thresh)
        hits = sum(1 for d in success_details if d.get('success_score', 0) >= thresh and d['all_matched'])
        rate = hits/total*100 if total > 0 else 0
        cumul[f'ge_{thresh}'] = {'total': total, 'hits': hits, 'rate': round(rate, 2)}

    return bin_results, cumul


def main():
    print("=" * 70)
    print("v12 Backtest: Comparing v10, v11, and v12 Models")
    print("=" * 70)

    filepath = 'pl3开奖历史.txt'
    lines = load_lines(filepath)
    draw_count = sum(1 for l in lines if parse_line(l))
    print(f"\nLoaded {draw_count} periods of historical data")

    print("\n--- Running Zu6 Hit Rate Backtests ---")
    v10_res = run_zu6_backtest_v10(lines, start_idx=100)
    v11_res = run_zu6_backtest_v11(lines, start_idx=100)
    v12_res = run_zu6_backtest_v12(lines, start_idx=100)

    print(f"\nv10:  {v10_res['zu6']['hit']}/{v10_res['zu6']['total']} = {v10_res['zu6']['rate']:.2f}%")
    print(f"v11:  {v11_res['zu6']['hit']}/{v11_res['zu6']['total']} = {v11_res['zu6']['rate']:.2f}%")
    print(f"v12:  {v12_res['zu6']['hit']}/{v12_res['zu6']['total']} = {v12_res['zu6']['rate']:.2f}%")

    print("\n--- Running ROI Simulations ---")
    v10_roi = run_roi_simulation(lines, 'v10')
    v11_roi = run_roi_simulation(lines, 'v11')
    v12_roi = run_roi_simulation(lines, 'v12')

    print(f"\nv10 ROI:  {v10_roi['roi']:.2f}% (Profit: {v10_roi['profit']:,})")
    print(f"v11 ROI:  {v11_roi['roi']:.2f}% (Profit: {v11_roi['profit']:,})")
    print(f"v12 ROI:  {v12_roi['roi']:.2f}% (Profit: {v12_roi['profit']:,})")

    print("\n--- Success Score Threshold Analysis (v12) ---")
    v12_bins, v12_cumul = analyze_success_scores(v12_res['success_details'])
    print("\nBy score bin:")
    for label, data in v12_bins.items():
        print(f"  {label}: {data['total']} cases, {data['hits']} hits, rate={data['rate']}%")
    print("\nCumulative thresholds:")
    for key, data in v12_cumul.items():
        print(f"  score >= {key.split('_')[1]}: {data['total']} cases, {data['hits']} hits, rate={data['rate']}%")

    # Build report
    report = {
        'metadata': {'total_periods': draw_count, 'timestamp': '2026-07-30'},
        'zu6_comparison': {
            'v10': {'hits': v10_res['zu6']['hit'], 'total': v10_res['zu6']['total'], 'rate': v10_res['zu6']['rate'], 'hit_dist': v10_res['hit_dist']},
            'v11': {'hits': v11_res['zu6']['hit'], 'total': v11_res['zu6']['total'], 'rate': v11_res['zu6']['rate'], 'hit_dist': v11_res['hit_dist']},
            'v12': {'hits': v12_res['zu6']['hit'], 'total': v12_res['zu6']['total'], 'rate': v12_res['zu6']['rate'], 'hit_dist': v12_res['hit_dist'],
                    'score_analysis': {'bins': v12_bins, 'cumulative': v12_cumul}}
        },
        'roi_comparison': {'v10': v10_roi, 'v11': v11_roi, 'v12': v12_roi}
    }

    output_path = 'v12_backtest_results.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n\nResults saved to {output_path}")

    # Summary
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print(f"\nModel          | Zu6 Hit Rate   |   ROI     | Sharpe")
    print("-" * 55)
    print(f"v7 (baseline)   | 18.44%         |  N/A      | N/A")
    print(f"v10             | {v10_res['zu6']['rate']:9.2f}% | {v10_roi['roi']:7.2f}% | {v10_roi['sharpe']:6.2f}")
    print(f"v11             | {v11_res['zu6']['rate']:9.2f}% | {v11_roi['roi']:7.2f}% | {v11_roi['sharpe']:6.2f}")
    print(f"v12             | {v12_res['zu6']['rate']:9.2f}% | {v12_roi['roi']:7.2f}% | {v12_roi['sharpe']:6.2f}")

    best = max(['v10','v11','v12'], key=lambda m: ([v10_res,v11_res,v12_res][['v10','v11','v12'].index(m)]['zu6']['rate']))
    idx = ['v10','v11','v12'].index(best)
    print(f"\nBest model: {best} with {([v10_res,v11_res,v12_res][idx])['zu6']['rate']:.2f}% zu6 hit rate")


if __name__ == '__main__':
    main()
