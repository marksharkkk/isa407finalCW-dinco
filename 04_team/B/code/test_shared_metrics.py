"""Regression checks for scientifically consequential metric conventions."""
import math
import random
import unittest
from b_shared_metrics import metrics


class SharedMetricTests(unittest.TestCase):
    def test_known_tied_ranking(self):
        m=metrics([1,0,1,0],[.9,.5,.5,.1])
        self.assertAlmostEqual(m['AUROC'],.875)
        self.assertAlmostEqual(m['AUPRC'],5/6)
        self.assertAlmostEqual(m['AURC'],(0+.25+1/3+.5)/4)
        self.assertAlmostEqual(m['SelAcc60'],2/3) # ceil(2.4), as in A

    def test_constant_has_no_selective_skill(self):
        y=[1,0,1,0,0]
        m=metrics(y,[.4]*len(y))
        self.assertAlmostEqual(m['ECE'],0)
        self.assertAlmostEqual(m['AUROC'],.5)
        self.assertAlmostEqual(m['AUPRC'],.4)
        self.assertAlmostEqual(m['SelAcc60'],.4)
        self.assertAlmostEqual(m['AURC'],.6)

    def test_row_order_does_not_break_ties(self):
        pairs=[(.5,1),(.5,0),(.9,1),(.1,0),(.5,1),(.1,1)]
        expected=metrics([r[1] for r in pairs],[r[0] for r in pairs])
        for seed in range(10):
            random.Random(seed).shuffle(pairs)
            actual=metrics([r[1] for r in pairs],[r[0] for r in pairs])
            for k in expected:self.assertAlmostEqual(expected[k],actual[k])

    def test_invalid_scores_fail(self):
        for p in [[math.nan],[1.1],[-.1]]:
            with self.assertRaises(ValueError):metrics([1],p)


if __name__=='__main__':unittest.main()
