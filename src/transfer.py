"""Physical transfer line driven by external (ship, batch) requests."""
from dataclasses import dataclass
from math import isfinite, isclose
from .tank import Tank


@dataclass(frozen=True)
class Batch:
    kg: float
    release: int
    due: int

    def __post_init__(self):
        if (not isfinite(self.kg) or self.kg <= 0 or type(self.release) is not int or
                type(self.due) is not int or not 0 <= self.release <= self.due):
            raise ValueError('invalid batch')


@dataclass(frozen=True)
class Outage:
    device: str
    start: int
    end: int
    ship: int | None = None

    def __post_init__(self):
        if (self.device not in ('load', 'unload', 'pump', 'sail') or
                type(self.start) is not int or type(self.end) is not int or
                not 0 <= self.start < self.end or
                (self.ship is not None and (self.device in ('load', 'unload') or
                                            type(self.ship) is not int or self.ship < 0))):
            raise ValueError('invalid outage')


@dataclass
class Ship:
    tank: Tank
    phase: str = 'idle'
    job: int | None = None
    kg: float = 0.
    remaining_m: float = 0.
    arrival: int = -1


def portion(left, rate):
    # Avoid an extra minute when a decimal service rate leaves rounding dust.
    return left if isclose(left, rate, rel_tol=1e-12) else min(left, rate)


class Transfer:
    def __init__(self, cfg, jobs, outages=()):
        self.cfg = cfg
        self.jobs = tuple(jobs)
        self.outages = tuple(outages)
        if any(o.ship is not None and o.ship >= cfg.ships for o in self.outages):
            raise ValueError('unknown ship')
        self.ships = [Ship(Tank(cfg)) for _ in range(cfg.ships)]
        self.source = [j.kg for j in self.jobs]
        self.received = [0.] * len(self.jobs)
        self.owner = [None] * len(self.jobs)
        self.done = [None] * len(self.jobs)
        self.low = [0] * len(self.jobs)
        self.t = 0
        self.check()

    def blocked(self, device, i=None):
        return any(o.device == device and o.start <= self.t < o.end and
                   o.ship in (None, i) for o in self.outages)

    def available(self):
        if self.blocked('load') or any(s.phase == 'load' for s in self.ships):
            return [], []
        return ([i for i, s in enumerate(self.ships) if s.phase == 'idle'],
                [j for j, b in enumerate(self.jobs) if b.release <= self.t and
                 self.owner[j] is None and b.kg <= self.cfg.max_kg])

    def step(self, request=None):
        if request is not None:
            i, j = request
            free, ready = self.available()
            if type(i) is not int or type(j) is not int or i not in free or j not in ready:
                raise ValueError('infeasible request')
            self.owner[j] = i
            self.ships[i].job = j
            self.ships[i].phase = 'load'
        if not self.blocked('unload') and not any(s.phase == 'unload' for s in self.ships):
            queue = [(s.arrival, i) for i, s in enumerate(self.ships) if s.phase == 'queue']
            if queue:
                self.ships[min(queue)[1]].phase = 'unload'
        trace = [self._advance(i, s) for i, s in enumerate(self.ships)]
        self.t += 1
        self.check()
        return trace

    def _advance(self, i, s):
        c = self.cfg
        p, j, before, initial = s.phase, s.job, s.kg, s.tank.do
        device = 'sail' if p in ('out', 'return') else p
        stopped = self.blocked(device, i)
        if p == 'load' and not stopped:
            kg = portion(self.source[j], c.load_kg_min)
            self.source[j] -= kg
            s.kg += kg
            if self.source[j] == 0:
                s.phase, s.remaining_m = 'out', c.distance_m
        elif p in ('out', 'return') and not stopped:
            s.remaining_m = s.remaining_m - portion(s.remaining_m, c.speed_m_min)
            if not s.remaining_m:
                if p == 'out':
                    s.phase, s.arrival = 'queue', self.t + 1
                else:
                    s.phase = 'idle'
        elif p == 'unload' and not stopped:
            kg = portion(s.kg, c.unload_kg_min)
            self.received[j] += kg
            s.kg -= kg
            if s.kg == 0:
                self.done[j] = self.t + 1
                s.phase, s.job, s.remaining_m = 'return', None, c.distance_m

        factor = (c.handling_factor if p in ('load', 'unload') and not stopped
                  else c.travel_factor if p == 'out' and not stopped else 1.)
        mean = (before + s.kg) / 2
        pump = not self.blocked('pump', i)
        air, draw, used, unmet = s.tank.advance(mean, factor, pump)
        if mean and min(initial, s.tank.do) < c.threshold:
            self.low[j] += 1
        return dict(t=self.t, ship=i, job=j, phase=p, next_phase=s.phase, stopped=stopped,
                    pump=pump, kg=s.kg, density=s.kg*1000/c.water_l, distance=s.remaining_m,
                    do_start=initial, do_end=s.tank.do, air=air, draw=draw, stock=s.tank.stock,
                    used=used, unmet=unmet, mean_kg=mean)

    def check(self):
        for role in ('load', 'unload'):
            if sum(s.phase == role for s in self.ships) > 1:
                raise ArithmeticError('resource conflict')
        cargo = {}
        for i, s in enumerate(self.ships):
            if not 0 <= s.kg <= self.cfg.max_kg + 1e-9:
                raise ArithmeticError('capacity')
            if s.job is None:
                if s.kg or s.phase not in ('idle', 'return'):
                    raise ArithmeticError('unassigned cargo')
            else:
                if (s.job in cargo or self.owner[s.job] != i or
                        s.phase not in ('load', 'out', 'queue', 'unload')):
                    raise ArithmeticError('ownership')
                cargo[s.job] = s.kg
        for j, b in enumerate(self.jobs):
            mass = self.source[j] + cargo.get(j, 0.) + self.received[j]
            active = self.owner[j] is not None and self.done[j] is None
            if (min(self.source[j], self.received[j]) < 0 or
                    not isclose(mass, b.kg, abs_tol=1e-9) or active != (j in cargo) or
                    (self.done[j] is not None and not isclose(self.received[j], b.kg))):
                raise ArithmeticError('mass or assignment')

    def metrics(self):
        completed = [j for j, end in enumerate(self.done) if end is not None]
        return dict(completed=len(completed), received_kg=sum(self.received),
                    safe_timely_kg=sum(self.jobs[j].kg for j in completed
                                       if self.done[j] <= self.jobs[j].due and not self.low[j]),
                    low_batches=sum(n > 0 for n in self.low), low_minutes=sum(self.low),
                    draw_mg=sum(s.tank.draw for s in self.ships),
                    unmet_mg=sum(s.tank.unmet for s in self.ships))
