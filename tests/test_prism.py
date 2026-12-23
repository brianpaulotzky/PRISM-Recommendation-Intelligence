import unittest
import numpy as np
from prism import metrics,rank,split

class TestRanking(unittest.TestCase):
    def test_split_strict_and_complete(self):
        rows=np.array([[1,i,5,t] for i,t in enumerate([1,2,3,4,5,6,7,8,9,9])])
        train,test,cutoff=split(rows)
        self.assertLess(train[:,3].max(),test[:,3].min())
        self.assertEqual(len(train)+len(test),len(rows))
        self.assertEqual(cutoff,9)
    def test_seen_mask_and_tie(self):
        self.assertEqual(rank(np.array([9,2,2,1]),np.array([True,False,False,False]),2).tolist(),[1,2])
    def test_perfect(self):
        m=metrics(np.array([1,2]),{1,2},2)
        self.assertTrue(all(abs(x-1)<1e-12 for x in m.values()))
    def test_partial(self):
        m=metrics(np.array([3,1]),{1,2},2)
        self.assertEqual(m["recall"],.5)
        self.assertEqual(m["precision"],.5)
        self.assertEqual(m["mrr"],.5)
        self.assertEqual(m["map"],.25)
    def test_miss(self):
        self.assertTrue(all(x==0 for x in metrics(np.array([3,4]),{1,2},2).values()))

if __name__=="__main__": unittest.main()
