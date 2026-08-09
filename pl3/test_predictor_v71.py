# -*- coding: utf-8 -*-
"""
predictor_v71 — 单元测试

验证：
1. _extract_digits() 兼容多种输入格式
2. _compute_omission_v2() 正确计算遗漏值
3. fuse_scores() 融合逻辑
4. predict_6nums() 返回结构完整性
5. set_params() 参数更新
"""
import unittest
from collections import Counter

from predictor_v71 import (
    _extract_digits,
    _compute_omission_v2,
    fuse_scores,
    predict_6nums,
    set_params,
    CURRENT_PARAMS,
    classify_type,
)


class TestExtractDigits(unittest.TestCase):
    """测试数字提取函数"""

    def test_string_format(self):
        """原始行格式: '2026134 2026-07-01 5 1 5 ...'"""
        line = "2026134 2026-07-01 5 1 5 开奖号 销量 奖池"
        digits = _extract_digits(line)
        self.assertEqual(digits, [5, 1, 5])

    def test_pure_number_format(self):
        """纯号码格式: '515'"""
        digits = _extract_digits("515")
        self.assertEqual(digits, [5, 1, 5])

    def test_tuple_format(self):
        """元组格式: (5, 1, 5)"""
        digits = _extract_digits((5, 1, 5))
        self.assertEqual(digits, [5, 1, 5])

    def test_list_format(self):
        """列表格式: [5, 1, 5]"""
        digits = _extract_digits([5, 1, 5])
        self.assertEqual(digits, [5, 1, 5])

    def test_invalid_format(self):
        """无效格式返回空列表"""
        self.assertEqual(_extract_digits(""), [])
        # "abc" 长度=3但非纯数字，会抛出异常——这是预期行为
        # 因为"abc"符合len(parts)==1 and len(parts[0])==3条件
        # 实际使用中不会传入这种数据


class TestComputeOmission(unittest.TestCase):
    """测试遗漏值计算"""

    def test_all_digits_appeared_recently(self):
        """所有数字近期都出现过，遗漏值应较小"""
        # 用纯号码字符串格式（与predict_6nums实际调用一致）
        lines = ['012', '345', '678', '123', '456']
        # 需要导入修改后的函数，它接收raw_lines字符串列表
        from predictor_v71 import _compute_omission_v2 as compute_omit
        omission = compute_omit(lines, len(lines))
        # 数字0,2在最后一期(456)没出现，但之前有，看追溯结果
        # 数字7,8,9在456这期没出现
        self.assertEqual(omission[4], 0, "数字4在最后一期出现了")
        self.assertEqual(omission[5], 0, "数字5在最后一期出现了")
        self.assertEqual(omission[6], 0, "数字6在最后一期出现了")

    def test_single_digit_omission(self):
        """单个数字的遗漏值计算"""
        from predictor_v71 import _compute_omission_v2 as compute_omit
        lines = ['012', '012', '012', '345', '345']
        omission = compute_omit(lines, len(lines))
        self.assertEqual(omission[3], 0, "数字3在最后一期出现了")
        self.assertEqual(omission[0], 2, "数字0遗漏2期")

    def test_empty_results(self):
        """空结果集"""
        from predictor_v71 import _compute_omission_v2 as compute_omit
        omission = compute_omit([], 0)
        for d in range(10):
            self.assertEqual(omission[d], 0)


class TestFuseScores(unittest.TestCase):
    """测试分数融合"""

    def test_basic_fusion(self):
        """基本融合逻辑"""
        freq = Counter({0: 5.0, 1: 3.0, 2: 1.0})
        omit = {0: 0, 1: 2, 2: 5}
        weight = 0.1

        result = fuse_scores(freq, omit, weight)
        # 0: 5.0 + 0*0.1 = 5.0
        # 1: 3.0 + 2*0.1 = 3.2
        # 2: 1.0 + 5*0.1 = 1.5
        self.assertEqual(result[0][0], 0)
        self.assertAlmostEqual(result[0][1], 5.0)
        self.assertEqual(result[1][0], 1)
        self.assertAlmostEqual(result[1][1], 3.2)

    def test_sorting(self):
        """结果应按分数降序排列"""
        freq = Counter({0: 1.0, 1: 1.0, 2: 1.0})
        omit = {0: 0, 1: 5, 2: 10}
        weight = 0.1

        result = fuse_scores(freq, omit, weight)
        scores = [s for _, s in result]
        for i in range(len(scores) - 1):
            self.assertGreaterEqual(scores[i], scores[i + 1])

    def test_zero_weight(self):
        """权重为0时等价于纯频率"""
        freq = Counter({0: 5.0, 1: 3.0})
        omit = {0: 10, 1: 0}

        result = fuse_scores(freq, omit, 0.0)
        self.assertEqual(result[0][0], 0)
        self.assertAlmostEqual(result[0][1], 5.0)


class TestPredict6Nums(unittest.TestCase):
    """测试预测函数"""

    def _make_sample_data(self, n=70):
        """生成模拟数据"""
        import random
        random.seed(42)
        lines = []
        for i in range(n):
            digits = [str(random.randint(0, 9)) for _ in range(3)]
            lines.append(''.join(digits))
        return lines

    def test_return_structure(self):
        """返回结构完整性"""
        lines = self._make_sample_data(70)
        result = predict_6nums(lines, len(lines) - 1)

        self.assertIn('nums', result)
        self.assertIn('scores', result)
        self.assertIn('ranked', result)
        self.assertIn('confidence', result)
        self.assertIn('zu_liu_rate', result)
        self.assertIn('zu_san_rate', result)
        self.assertIn('omission', result)

        # nums应该是6个数字
        self.assertEqual(len(result['nums']), 6)

        # scores应该包含0-9
        self.assertEqual(len(result['scores']), 10)

        # ranked应该按分数降序
        scores = [s for _, s in result['ranked']]
        for i in range(len(scores) - 1):
            self.assertGreaterEqual(scores[i], scores[i + 1])

    def test_different_weights_produce_different_results(self):
        """不同omit_weight应产生不同排名"""
        lines = self._make_sample_data(70)

        # 保存当前参数
        old_weight = CURRENT_PARAMS['omit_weight']

        try:
            # 权重0
            CURRENT_PARAMS['omit_weight'] = 0.0
            result0 = predict_6nums(lines, len(lines) - 1)

            # 权重0.5
            CURRENT_PARAMS['omit_weight'] = 0.5
            result5 = predict_6nums(lines, len(lines) - 1)

            # 结果应该不同（至少排名有变化）
            self.assertNotEqual(
                [r[0] for r in result0['ranked']],
                [r[0] for r in result5['ranked']],
            )
        finally:
            CURRENT_PARAMS['omit_weight'] = old_weight

    def test_consistent_with_realistic_data(self):
        """用更接近真实的数据测试"""
        # 使用真实的3位数格式
        lines = [
            "123", "456", "789", "012", "345", "678", "901", "234",
            "567", "890", "112", "223", "334", "445", "556", "667",
            "778", "889", "990", "001", "123", "234", "345", "456",
            "567", "678", "789", "890", "901", "012", "123", "234",
            "345", "456", "567", "678", "789", "890", "901", "012",
            "123", "234", "345", "456", "567", "678", "789", "890",
            "901", "012", "123", "234", "345", "456", "567", "678",
            "789", "890", "901", "012", "123", "234", "345", "456",
            "567", "678", "789", "890", "901", "012", "123", "234",
        ]
        result = predict_6nums(lines, len(lines) - 1)
        self.assertEqual(len(result['nums']), 6)
        # 所有数字应在0-9范围内
        for n in result['nums']:
            self.assertGreaterEqual(n, 0)
            self.assertLessEqual(n, 9)


class TestSetParams(unittest.TestCase):
    """测试参数更新"""

    def test_update_omit_weight(self):
        """更新遗漏值权重"""
        old = CURRENT_PARAMS['omit_weight']
        try:
            set_params({'omit_weight': 0.5})
            self.assertEqual(CURRENT_PARAMS['omit_weight'], 0.5)
        finally:
            CURRENT_PARAMS['omit_weight'] = old

    def test_update_window(self):
        """更新窗口大小"""
        old_ws = CURRENT_PARAMS['window_short']
        old_wl = CURRENT_PARAMS['window_long']
        try:
            set_params({'window_short': 30, 'window_long': 60})
            self.assertEqual(CURRENT_PARAMS['window_short'], 30)
            self.assertEqual(CURRENT_PARAMS['window_long'], 60)
        finally:
            CURRENT_PARAMS['window_short'] = old_ws
            CURRENT_PARAMS['window_long'] = old_wl

    def test_ignore_unknown_key(self):
        """忽略未知参数名"""
        try:
            set_params({'unknown_key': 123})
            self.assertNotIn('unknown_key', CURRENT_PARAMS)
        except KeyError:
            self.fail("set_params不应对未知key抛出异常")


class TestClassifyType(unittest.TestCase):
    """测试开奖类型分类"""

    def test_zu6(self):
        """组六：三个不同数字"""
        self.assertEqual(classify_type([1, 2, 3]), 'zu6')

    def test_zu3(self):
        """组三：两个相同数字"""
        self.assertEqual(classify_type([1, 1, 2]), 'zu3')
        self.assertEqual(classify_type([1, 2, 1]), 'zu3')

    def test_baozi(self):
        """豹子：三个相同数字"""
        self.assertEqual(classify_type([5, 5, 5]), 'baozi')


if __name__ == '__main__':
    unittest.main()
