from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_drive.experiments.pace_visibility import BinocularRays, _merge_ranges, stopping_lattice
from hybrid_drive.experiments.stereo_screen import _H, _W


def field(*,left_distance,right_distance):
    def disparity(distance):
        value=np.nan if distance is None else 640*1.6/distance
        return np.full((_H,_W),value,dtype=np.float32)
    snap=SimpleNamespace(content_sha256="ab"*32,ref_time_us=500_000)
    return BinocularRays.measured(snap,(1.8,.8,1.65),1.6,
                                  disparity(left_distance),disparity(right_distance))


def test_each_eye_must_have_a_positive_return_behind_the_point():
    point=((6.,0.,.6),)
    clear,=field(left_distance=10.,right_distance=10.).classify(point)
    absent,=field(left_distance=10.,right_distance=None).classify(point)
    contradicted,=field(left_distance=10.,right_distance=4.).classify(point)
    assert (int(clear),int(absent),int(contradicted))==(2,0,1)


def test_one_missing_centre_neighbour_cannot_be_filled_from_another_ray():
    # A missing 3x3 neighbourhood would hide measurement boundaries; an
    # apparent far range is not allowed to interpolate across that hole.
    l=np.full((_H,_W),102.4,dtype=np.float32)
    r=l.copy()
    point=np.array([[7.8,0.,.65]])
    u=int(np.rint((_W-1)/2-640*.8/6.))
    v=int(np.rint((_H-1)/2+640./6.))
    r[v,u-1]=np.nan
    snap=SimpleNamespace(content_sha256='0'*64,ref_time_us=500_000)
    q=BinocularRays.measured(snap,(1.8,.8,1.65),1.6,l,r)
    assert q.classify(point).tolist()==[0]


def test_wider_braking_paths_preserve_the_fixed_atlas_prefix():
    small,side=stopping_lattice(1.11,4.)
    large,more_side=stopping_lattice(2.2,4.)
    assert np.array_equal(small,large[:len(small)])
    assert np.array_equal(side,more_side[:len(side)])
    assert small[-1,0]<large[-1,0]
    with pytest.raises(ValueError,match='survey bound'):
        stopping_lattice(100.,4.)


def test_near_range_support_cannot_override_a_nearer_return():
    assert _merge_ranges(np.array([2,0,1,1]),np.array([1,2,2,0])).tolist()==[1,2,1,1]


def test_an_uncertain_near_return_is_not_a_hole_to_fill_using_another_scale():
    xyz=((7.8,0.,.65),)  # 6 m axial range
    marginal=field(left_distance=5.9,right_distance=5.9).classify(xyz)
    far=field(left_distance=9.,right_distance=9.).classify(xyz)
    assert marginal.tolist()==[3] and far.tolist()==[2]
    assert _merge_ranges(marginal,far).tolist()==[3]
