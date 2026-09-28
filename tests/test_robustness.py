import numpy as np
import pytest
import torch

from robustness.core import (Reservoir, combine_visits, gaussian_blur, mix_coefficient,
                             mix_states, regional_indices, select_learning_rate)
from robustness.run import new_test_indices, training_batch
from pilot.core import fixed_test_indices


def test_equal_size_disjoint_region_pools():
    y=np.repeat(np.arange(10),30)
    a,b=regional_indices(y,np.arange(len(y)),11)
    assert len(a)==len(b)==150
    assert not set(a)&set(b)
    np.testing.assert_array_equal(np.bincount(y[a]),np.bincount(y[b]))


def test_rate_selection_cannot_use_shift_or_test_outcomes():
    rows=[]
    for rate in [.003,.03]:
        for seed in [11,22]:
            for mode in ["local","regional"]:
                rows.append(dict(seed=seed,mode=mode,learning_rate=rate,condition="stay",split="validation",
                                 selection_loss=1. if rate==.003 else 2.))
    rows += [dict(seed=11,mode="local",learning_rate=.03,condition="noise_high",split="validation",selection_loss=-1000),
             dict(seed=11,mode="local",learning_rate=.03,condition="stay",split="test",selection_loss=-1000)]
    assert select_learning_rate(rows,[.003,.03],[11,22])["selected_learning_rate"]==.003
    with pytest.raises(ValueError):
        select_learning_rate(rows[1:],[.003,.03],[11,22])


def test_replay_reservoir_and_visit_merge_respect_capacity_and_provenance():
    a=Reservoir(8,11); a.observe(np.arange(100),0)
    b=Reservoir(8,22); b.observe(np.arange(100,200),1)
    assert len(a.items)==8 and a.seen==100
    history=combine_visits([a.items,b.items],8,33)
    assert len(history)==8
    assert sum(region==0 for _,region in history)==4
    assert all((index<100)==(region==0) for index,region in history)


def test_replay_replaces_current_examples_and_preserves_old_appearance():
    c=dict(clients_per_region=1,samples_per_client_round=4,replay_fraction=.25)
    pools=[[[np.array([i]) for i in range(10)]]] * 2
    domains=[torch.zeros(10,3,32,32),torch.ones(10,3,32,32)]
    visit=Reservoir(8,11)
    x,y,replayed=training_batch(c,dict(seed=11,mode="fixed_replay"),pools,domains,torch.arange(10),
                              [np.full(10,.1)]*2,1,0,"destination",1,[(4,0)],visit)
    assert len(x)==len(y)==4 and replayed==1 and visit.seen==3
    assert sorted(x.mean((1,2,3)).tolist())==[0.,1.,1.,1.]
    assert y[x.mean((1,2,3))==0].item()==4


def test_dwell_resets_only_for_movers_and_mixing_endpoints():
    c=dict(warmup_rounds=100,mixing_cap=.3,mixing_horizon=30)
    assert mix_coefficient("adaptive",1,True,c)==pytest.approx(1/30)
    assert mix_coefficient("adaptive",1,False,c)==.3
    assert mix_coefficient("adaptive",30,True,c)==.3
    a={"x":torch.tensor([1.])}; b={"x":torch.tensor([3.])}
    assert mix_states(a,b,0)["x"].item()==1
    assert mix_states(a,b,1)["x"].item()==3
    assert mix_states(a,b,.5)["x"].item()==2


def test_blur_preserves_constants_and_smooths_impulse():
    images=torch.ones(2,3,32,32)
    torch.testing.assert_close(gaussian_blur(images,1.2),images)
    impulse=torch.zeros(1,3,32,32); impulse[:,:,16,16]=1
    blurred=gaussian_blur(impulse,1.2)
    assert 0<blurred[0,0,16,16]<1
    assert blurred[0,0,16,17]>0


def test_new_test_subset_does_not_reuse_pilot_test_images():
    y=np.repeat(np.arange(10),1000)
    assert not set(new_test_indices(y,100))&set(fixed_test_indices(y,100))
