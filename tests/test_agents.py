import unittest
from scripts.simulate import network,episode,torch,Env,act
from configs.stage61 import MODES
from scripts.original import verify
class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def test_source(self):
        self.assertEqual(verify(),84)
    def test_models(self):
        for mode in MODES:
            for seed in (11,29):
                net=network(mode,seed)
                e=Env(992100,'normal',mode)
                self.assertEqual(net.critic(torch.tensor(e.central())).shape,(1,))
                obs=e.observe()
                ac,_=act(net,obs)
                self.assertTrue(all(0<=a<=len(o[4]) for a,o in zip(ac,obs)))
    def test_sample(self):
        net=network('base',11)
        r=episode('base','normal',992100,net)
        self.assertEqual(r,episode('base','normal',992100,net))
        self.assertEqual((r['timely_kg'],r['safe_kg'],r['decisions']),(330,812,28))
    def test_mandatory(self):
        e=Env(992100,'large','replan')
        net=network('replan',11)
        count=0
        torch.manual_seed(1992100)
        while not e.terminal:
            obs=e.observe()
            ac,_=act(net,obs)
            for o,a in zip(obs,ac):
                if o[3][6]==2:
                    self.assertEqual((a,len(o[4])),(1,1))
                    count+=1
            e.step(obs,ac)
        self.assertEqual(count,e.forced)
        self.assertGreater(count,0)

