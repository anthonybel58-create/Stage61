import unittest
from src.b04 import BEnv,admit,forecast,finish,risks,penalty,legacy_first,scenarios
from scripts.simulate import network,torch,act,Env,np
from configs.stage61 import H,TEST

class AdapterTests(unittest.TestCase):
    def test_grid(self):
        for t in range(12,106):
            self.assertTrue(len(forecast(t,True)))
        for path in scenarios():
            self.assertFalse(path[H])
    def test_unload(self):
        nxt=forecast(0,False)
        for t in [10,14,24,71,90]:
            end=finish(nxt,np.full((len(nxt),1),t),3)
            for i,path in enumerate(scenarios()):
                now=t
                while path[now]:
                    now+=1
                todo=3
                while todo:
                    now+=1
                    todo-=int(not path[now])
                self.assertEqual(now,end[i,0])
    def test_no_future(self):
        for p in TEST:
            e=BEnv(992100,p)
            x=admit(e,e.avail())
            e.cl[e.t+1:]=~e.cl[e.t+1:]
            e.o[e.t+1:]=~e.o[e.t+1:]
            np.testing.assert_array_equal(x,admit(e,e.avail()))
    def test_boundary(self):
        p,q,s=risks(np.array([0.,0.,1.,2.]))
        self.assertEqual((p,q,s),(.5,.25,1.25))
        self.assertEqual(penalty(p,q,s),60.75)
    def test_transition(self):
        torch.set_num_threads(1)
        net=network('replan',11)
        for part in ('gate','full'):
            a=BEnv(992101,'repeat',part)
            b=Env(992101,'repeat','base')
            torch.manual_seed(1992101)
            while not a.terminal:
                obs=a.observe()
                ac,_=act(net,obs)
                self.assertEqual(a.step(obs,ac),b.step(obs,ac))
                for field in ('ph','j','start','done','bad','end','deficit','count','last'):
                    np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
            self.assertEqual(a.result()['timely_kg'],b.result()['timely_kg'])
    def test_legacy_dock(self):
        a=Env(992100,'large','replan')
        net=network('replan',11)
        torch.manual_seed(1992100)
        seen=0
        while not a.terminal:
            obs=a.observe()
            for o in obs:
                if o[3][6]==2:
                    self.assertEqual(o[4][0],legacy_first(a,np.flatnonzero(a.ph==3)))
                    seen+=1
            a.step(obs,act(net,obs)[0])
        self.assertGreater(seen,0)

