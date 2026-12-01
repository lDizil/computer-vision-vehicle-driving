from hashlib import sha256

import numpy as np
import pytest
import torch
from safetensors.torch import save

from hybrid_drive.fast.metric_bev import BevGrid
from hybrid_drive.fast.metric_forecast import MetricForecastHead, decode_boxes
from hybrid_drive.fast.scene_fast_runtime import FrozenSceneFast, ReplacementBoxWeights


def test_replacement_is_explicit_and_does_not_mutate_the_baseline(tmp_path):
    base=FrozenSceneFast.__new__(FrozenSceneFast)
    base.box_head=MetricForecastHead(773).eval().requires_grad_(False)
    base.box_threshold=.2
    base.box_log_size_floor=-1.5
    base.road_head=object()
    trained=MetricForecastHead(773)
    with torch.no_grad():
        trained.objectness.bias.fill_(.7)
        base.box_head.objectness.bias.fill_(-.9)
    artifact=save(trained.state_dict())
    p=tmp_path/'boxes.safetensors'
    p.write_bytes(artifact)
    contract=ReplacementBoxWeights(p,sha256(artifact).hexdigest(),.42)
    new=base.with_replacement_boxes(contract)
    assert new.road_head is base.road_head and new.box_head is not base.box_head
    assert (base.box_threshold,base.box_log_size_floor)==(.2,-1.5)
    assert (new.box_threshold,new.box_log_size_floor)==(.42,-2.8)
    assert not new.box_head.training and not any(x.requires_grad for x in new.box_head.parameters())
    assert new.box_head.objectness.bias.item()==pytest.approx(.7)
    assert base.box_head.objectness.bias.item()==pytest.approx(-.9)
    p.write_bytes(artifact+b'changed')
    with pytest.raises(ValueError,match='artifact changed'):
        base.with_replacement_boxes(contract)


def test_pedestrian_length_is_available_only_to_the_calibrated_replacement_decoder():
    grid=BevGrid(rows=2,cols=2)
    visible=torch.ones((2,2),dtype=torch.bool)
    logits=torch.full((1,2,2),-9.)
    logits[0,0,0]=4.
    params=torch.zeros((1,10,2,2))
    params[0,3:6,0,0]=torch.from_numpy(np.log([.48/1.9,.45/4.5,1.67/1.7])).float()
    old,=decode_boxes((logits,params),visible,grid,threshold=.2)
    replacement,=decode_boxes((logits,params),visible,grid,threshold=.2,log_size_floor=-2.8)
    assert old.size_wlh[1]>.95
    assert replacement.size_wlh==pytest.approx((.48,.45,1.67),abs=1e-5)
    assert replacement.center_xyz==old.center_xyz and replacement.confidence==old.confidence
