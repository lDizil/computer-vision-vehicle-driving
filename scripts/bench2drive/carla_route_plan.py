"""Bench2Drive 0.0.4 GPS global-plan matching; evaluator-side Python 3.7."""

from bisect import bisect_left
from math import cos, hypot, isfinite, radians, sin
from numbers import Real

from carla_wire import RouteIntent


def calibrated_route_pace(max_speed_mps):
    # Leave headroom for the last measured Fast step without asking the
    # controller to translate above its calibrated velocity range.
    if max_speed_mps < 1.05:
        raise ValueError('Measured steering range does not cover minimum route pace')
    return max(.7, min(6., max_speed_mps-.35))


class GpsRoutePlan:
    def __init__(self, gps_plan, *, max_pace_mps=6.):
        if (isinstance(max_pace_mps, bool) or not isinstance(max_pace_mps, Real)
                or not isfinite(max_pace_mps) or not .7 <= max_pace_mps <= 6.):
            raise ValueError('Invalid calibrated route pace ceiling')
        self._max_pace_mps = float(max_pace_mps)
        if not isinstance(gps_plan, (list, tuple)) or not 2 <= len(gps_plan) <= 25_000:
            raise ValueError('Expected the evaluator dense GPS route')
        self._gps = []
        for point, _maneuver in gps_plan:
            if (type(point) is not dict or set(point) != {'lat', 'lon', 'z'} or
                    any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in point.values())
                    or not -85. <= point['lat'] <= 85. or not -180. <= point['lon'] <= 180.):
                raise ValueError('Invalid point in global GPS plan')
            self._gps.append((float(point['lat']), float(point['lon']), float(point['z'])))
        self._points = self._distance = None
        self._segment = 0
        self._progress = 0.

    def preview(self, fix, project):
        if self._points is None:
            points, distance = [], []
            for gps in self._gps:
                x, y, _ = project(gps)
                if not points:
                    points.append((x, y))
                    distance.append(0.)
                    continue
                gap = hypot(x - points[-1][0], y - points[-1][1])
                if gap < .01:
                    continue  # Valid duplicates at joins in the dense upstream route.
                if gap > 20.:
                    raise ValueError('Global GPS plan is not a continuous dense route')
                points.append((x, y))
                distance.append(distance[-1] + gap)
            if len(points) < 2 or distance[-1] > 25_000.:
                raise ValueError('Global GPS route lacks a nonzero bounded length')
            self._points, self._distance = points, distance

        x, y, _, _, _, heading = fix.pose_xyz_rpy_ue
        self._match(x, y)
        lookahead = min(12., max(4., 3. + .8 * max(0., fix.motion_ue[0])))
        target = min(self._distance[-1], self._progress + lookahead)
        tx, ty = self._point_at(target)
        dx, dy = tx - x, ty - y
        c, s = cos(radians(heading)), sin(radians(heading))
        # Preview farther than the steering point so Fast can start reducing
        # speed before the current heading is already incompatible with a turn.
        paces = [self._max_pace_mps]
        for ahead in (0.,2.,4.,6.,8.,12.,16.):
            at = self._progress + ahead
            if at + 3. > self._distance[-1]:
                break
            px, py = self._point_at(at)
            bx, by = self._point_at(max(0.,at - 3.))
            fx, fy = self._point_at(at + 3.)
            ux, uy, vx, vy = px-bx, py-by, fx-px, fy-py
            scale = hypot(ux,uy)*hypot(vx,vy)*hypot(fx-bx,fy-by)
            if scale <= .01:
                continue
            curvature = abs(2.*(ux*vy-uy*vx)/scale)
            if curvature >= .012:
                paces.append((min(6.**2, 1.4/curvature) + 2.*1.8*max(0.,ahead-2.))**.5)
        pace = min(paces)
        return RouteIntent(c * dx + s * dy, s * dx - c * dy, self._distance[-1] - self._progress, pace)

    def _point_at(self, distance):
        j = max(1,bisect_left(self._distance,distance))
        a, b = self._points[j-1], self._points[j]
        k = (distance-self._distance[j-1])/(self._distance[j]-self._distance[j-1])
        return a[0] + k*(b[0]-a[0]), a[1] + k*(b[1]-a[1])

    def _match(self, x, y):
        # Constrain the cursor to nearby forward segments, so a route which
        # crosses itself cannot silently jump to the later traversal.
        last = min(len(self._points) - 1, bisect_left(self._distance, self._progress + 14.))
        best = None
        for i in range(self._segment, last):
            a, b = self._points[i], self._points[i + 1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            span = self._distance[i + 1] - self._distance[i]
            fraction = ((x - a[0]) * dx + (y - a[1]) * dy) / span**2
            lo = max(0., (self._progress - self._distance[i]) / span)
            fraction = min(1., max(lo, fraction))
            candidate = (hypot(x - (a[0] + fraction * dx), y - (a[1] + fraction * dy)),
                         self._distance[i] + fraction * span, i)
            if best is None or candidate < best:
                best = candidate
        if best is None or best[0] > 8.:
            raise ValueError('Ego is outside the local corridor of the supplied GPS route')
        _, self._progress, self._segment = best
