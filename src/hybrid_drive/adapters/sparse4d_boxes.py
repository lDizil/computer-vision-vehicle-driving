"""Normalize the dimensions carried by the pinned Sparse4D capture adapter."""

from dataclasses import replace

from hybrid_drive.fast.forecast_proposals import ForecastObject


_PINNED_RUNTIME = 'mv-sparse4dv3-aligned-trace-runtime-v1'
_PINNED_SOURCE = '4ec96edf0e7d9e80fbd75ef22e1d51a937d3a750'
_PINNED_DECODER = '00191461b00aa8ca8dfd8d1fb0b3ae83dd09b96ab7dac822a660c63280fa18c0'


def canonical_sparse4d_size(native_length_width_height):
    # Sparse4D output_to_nusc_box takes [1, 0, 2] for width/length/height.
    # Its yaw already points along the length axis; do not rotate it again.
    length,width,height = native_length_width_height
    return width,length,height


class CanonicalSparse4DObserver:
    """Repair the specific legacy capture of decoded LWH in a WLH field.

    This is not a class/shape heuristic and is never applied to canonical
    observers. Positions, orientations, measured velocity and IDs are unchanged.
    """

    def __init__(self,legacy_capture):
        self.legacy_capture=legacy_capture

    def observe(self,previous,current):
        actors,audit = self.legacy_capture.observe(previous,current)
        runtime = audit.get('runtime',{})
        if (audit.get('schema')!='mv-independent-metric-pair-v1' or 'canonical_size_order' in audit
                or runtime.get('schema')!=_PINNED_RUNTIME or runtime.get('source_commit')!=_PINNED_SOURCE
                or runtime.get('trace_py_sha256')!=_PINNED_DECODER or runtime.get('decoder_output_unchanged') is not True):
            raise ValueError('The LWH correction is bound to the pinned raw Sparse4D decoder')
        if audit.get('current_snapshot_sha256')!=current.content_sha256 or audit.get('previous_snapshot_sha256')!=previous.content_sha256:
            raise ValueError('The original observation packet is not the current captured pair')
        records={row['object_id']:row for row in audit['actors']}
        if len(records)!=len(actors) or set(records)!={a.object_id for a in actors}:
            raise ValueError('The raw actor list and its capture provenance differ')
        result=[]
        details=[]
        for actor in actors:
            raw=records[actor.object_id]
            if not isinstance(actor,ForecastObject) or tuple(raw['size_wlh'])!=actor.size_wlh:
                raise ValueError('Cannot normalize a different raw actor')
            fixed=replace(actor,size_wlh=canonical_sparse4d_size(actor.size_wlh))
            result.append(fixed)
            details.append(raw|{'size_wlh':list(fixed.size_wlh),'native_size_lwh':list(actor.size_wlh)})
        return tuple(result),audit|{'actors':details,'canonical_size_order':'width,length,height'}
