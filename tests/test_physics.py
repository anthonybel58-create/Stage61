import unittest
import numpy as np
from src.environment import Env
from configs.stage61 import H

class PhysicalTests(unittest.TestCase):
    def test_release_and_seed(self):
        e=Env(992100,'normal','base')
        self.assertEqual((e.n,e.k,H),(15,2,150))
        self.assertEqual(e.t,e.a[:,0].min())
        np.testing.assert_array_equal(e.a,Env(e.seed,e.p,'base').a)
        self.assertTrue((e.a[e.avail(),0]<=e.t).all())
        self.assertEqual(e.central().shape,(14,))
        self.assertFalse(np.array_equal(e.a,Env(e.seed+1,e.p,'base').a))

    def test_minute_balance(self):
        e=Env(992100,'repeat','base')
        observed=set()
        while not e.terminal:
            ob=e.observe()
            for k,role,f,g,ids in ob:
                self.assertEqual(f.shape,(len(ids),10))
                self.assertEqual(g.shape,(7,))
                if not role:
                    self.assertTrue(set(ids)<=set(e.avail()))
            old=e.t
            e.step(ob,np.array([int(bool(len(x[4]))) for x in ob]))
            for t in range(old+1,e.t+1):
                ph,js,_=e.hist[t]
                self.assertLessEqual(sum(ph==1),1)
                self.assertLessEqual(sum(ph==4),1)
                busy=js[ph>0]
                self.assertEqual(len(set(busy)),len(busy))
                observed.update(ph)
            mask=(e.start>=0)&(e.done<0)
            self.assertEqual(e.total,sum(e.a[m,1].sum() for m in [e.start<0,mask,e.done>=0]))
            self.assertTrue(np.all(e.start[e.start>=0]>=e.a[e.start>=0,0]))
        self.assertEqual(observed,set(range(6)))
        self.assertGreater(e.arbitrations,0)
        self.assertEqual(e.count.sum(),H*e.k)
        self.assertEqual(len(e.hist),H+1)
        self.assertTrue(e.bad.any())
        low=[]
        for j in np.flatnonzero(e.start>=0):
            end=e.done[j] if e.done[j]>=0 else H
            rate=max(0,(.3*e.a[j,1]-e.a[j,6])*1000/180000)
            low.extend(max(0,5-e.a[j,7]+rate*dt) for dt in range(1,end-e.start[j]+1))
        self.assertAlmostEqual(sum(low),e.deficit)
        self.assertEqual(sum(x>1e-9 for x in low),e.bad_minutes)
        r=e.result()
        self.assertLessEqual(r['timely_kg'],r['safe_kg'])
        self.assertAlmostEqual(r['safe_pct'],100*r['timely_kg']/e.total)

    def test_snapshot(self):
        e=Env(992100,'large_shift','base')
        ages=[]
        while not e.terminal:
            _,age,closed,z=e.est(e.avail())
            expected=max(0,np.flatnonzero(~e.o[:e.t+1])[-1]-5)
            self.assertEqual(e.last,expected)
            self.assertEqual(age,e.t-expected)
            np.testing.assert_array_equal(z,e.hist[expected][0])
            self.assertEqual(closed,e.cl[expected])
            ages.append(age)
            ob=e.observe()
            self.assertEqual(e.step(ob,np.zeros(len(ob),int)),0)
        self.assertGreater(max(ages),30)
        self.assertEqual(e.result()['safe_pct'],0)

    def test_reward(self):
        e=Env(992100,'normal','base')
        total=0
        while not e.terminal:
            ob=e.observe()
            total+=e.step(ob,np.array([int(len(x[4])>0) for x in ob]))
        r=e.result()
        expected=(.05*e.a[e.done>=0,1].sum()+r['timely_kg']-.5*e.a[e.bad,1].sum())/e.total-.35*int(e.bad.any())
        self.assertAlmostEqual(total,expected)

