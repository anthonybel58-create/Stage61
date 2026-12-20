import fish_stage61 as m
m.torch.set_num_threads(1)
for mode in ['frozen','base','credit','replan','compress','all','old_recovery','safe']:
 for seed in [11,29]:m.evaluate(mode,seed,6)
for seed in [11,29]:
 for policy in ['greedy','grouped']:m.evaluate('base',seed,1,policy,profiles=['normal','long','scale240'])
