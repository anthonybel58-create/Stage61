"""Side-by-side replay without relying on archived timing or training state."""
import sys
from unittest import TestCase
from scripts.original import DATA
from scripts.simulate import torch,network,act,Env,np
from configs.stage61 import TEST
sys.path.insert(0,str(DATA))
import fish_stage61 as old
sys.path.pop(0)

class Equivalence(TestCase):
    def test_steps(self):
        torch.set_num_threads(1)
        for profile in TEST:
            for mode in ['base','replan']:
                with self.subTest(profile=profile,mode=mode):
                    a=Env(992100,profile,mode)
                    b=old.Env(992100,profile,mode)
                    current=network(mode,11)
                    archived=old.load(11,mode).eval()
                    torch.manual_seed(1992100)
                    for name in ('a','cl','o'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    while not a.terminal:
                        self.assertFalse(b.terminal)
                        p,q=a.observe(),b.observe()
                        self.assertEqual(len(p),len(q))
                        for x,y in zip(p,q):
                            for u,v in zip(x,y):
                                np.testing.assert_array_equal(u,v)
                        np.testing.assert_array_equal(a.central(),b.central())
                        state=torch.get_rng_state()
                        x,l=act(current,p)
                        torch.set_rng_state(state)
                        y,h=old.act(archived,q)
                        np.testing.assert_array_equal(x,y)
                        np.testing.assert_array_equal(l,h)
                        self.assertEqual(a.step(p,x),b.step(q,y))
                        for name in ('t','ph','j','end','start','done','bad','last','r','count','deficit','oxygen'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertTrue(b.terminal)
                    self.assertEqual(a.result(),b.result())

