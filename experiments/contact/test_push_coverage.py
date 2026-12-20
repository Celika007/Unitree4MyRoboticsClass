"""Cross-check scoring against float64 half-plane clipping and analytic cases."""
import unittest

import numpy as np

from run import coverage, rectangles


def cross(a,b):
    return a[0]*b[1]-a[1]*b[0]


def clip_area(poly,boundary):
    poly=list(poly.astype(float))
    for a,b in zip(boundary,np.roll(boundary,-1,axis=0)):
        edge=b-a
        output=[]
        if not poly:
            return 0.
        for prev,cur in zip(poly[-1:]+poly[:-1],poly):
            u,v=cross(edge,prev-a),cross(edge,cur-a)
            if (u>0)!=(v>0):
                output.append(prev+(cur-prev)*(u/(u-v)))
            if v>=0:
                output.append(cur)
        poly=output
    return abs(sum(cross(p,q) for p,q in zip(poly,poly[1:]+poly[:1])))/2


class CoverageTests(unittest.TestCase):
    def test_geometry(self):
        base=np.array([.46,.01,.1])
        self.assertAlmostEqual(coverage(base,base),1.,places=6)
        self.assertEqual(coverage(base+[.2,0,0],base),0.)
        p=np.array([.45725806,.00741786,.07733643])
        g=np.array([.4572539,.0072858,.07350063])
        self.assertGreater(coverage(p,g),.99)

    def test_independent_intersections(self):
        rng=np.random.default_rng(10)
        for scale in (1e-5,1e-3,.01,.06):
            for _ in range(100):
                g=rng.uniform([.3,-.1,-3],[.5,.1,3])
                p=g+rng.normal(0,[scale,scale,scale*12])
                ref=sum(clip_area(a,b.astype(float)) for a in rectangles(p) for b in rectangles(g))
                self.assertAlmostEqual(coverage(p,g),ref/(.048*.018+.018*.066),delta=1e-5)


if __name__=="__main__":
    unittest.main()
