"""Standalone one-minute, mixed-water oxygen balance. Oxygen mass in mg."""
from dataclasses import dataclass, fields
from pathlib import Path
from math import expm1, isfinite, isclose
import json


@dataclass(frozen=True)
class Equipment:
    ships: int
    water_l: float
    max_air_lpm: float
    air_lpm: float
    capacity_kg: float
    density_limit: float
    load_kg_min: float
    unload_kg_min: float
    distance_m: float
    speed_m_min: float
    initial_do: float
    saturation: float
    kla_min: float
    demand_mg_kg_h: float
    handling_factor: float
    travel_factor: float
    threshold: float
    reserve_mg: float
    limit_mg_min: float
    efficiency: float
    trigger: float

    @classmethod
    def load(cls, path=Path(__file__).resolve().parents[1] / 'configs/physical.json'):
        return cls(**json.loads(Path(path).read_text(encoding='utf8')))

    def __post_init__(self):
        zero_ok = {'initial_do', 'reserve_mg', 'air_lpm', 'kla_min',
                   'limit_mg_min', 'demand_mg_kg_h'}
        for f in fields(self):
            x = getattr(self, f.name)
            if (type(x) not in (int, float) or not isfinite(x) or
                    x < 0 or (x == 0 and f.name not in zero_ok)):
                raise ValueError(f.name)
        if type(self.ships) is not int or self.air_lpm > self.max_air_lpm or self.efficiency > 1:
            raise ValueError('invalid fleet, air flow or efficiency')

    @property
    def max_kg(self):
        return min(self.capacity_kg, self.water_l * self.density_limit / 1000)


class Tank:
    def __init__(self, cfg):
        self.cfg = cfg
        self.water = cfg.initial_do * cfg.water_l
        self.stock = cfg.reserve_mg
        self.air = self.draw = self.used = self.unmet = 0.

    @property
    def do(self):
        return self.water / self.cfg.water_l

    def advance(self, mean_kg, factor, pump=True):
        c = self.cfg
        if not (0 <= mean_kg <= c.max_kg + 1e-9 and isfinite(factor) and factor > 0):
            raise ValueError('invalid load or demand factor')
        k = c.kla_min * c.air_lpm / c.max_air_lpm if pump else 0.
        air = (c.water_l * c.saturation - self.water) * -expm1(-k)
        need = max(0., c.water_l * c.trigger - (self.water + air))
        draw = min(self.stock, c.limit_mg_min, need / c.efficiency) if mean_kg else 0.
        available = self.water + air + c.efficiency * draw
        demand = mean_kg * c.demand_mg_kg_h * factor / 60
        used = min(available, demand)
        self.water = available - used
        self.stock -= draw
        self.air += air
        self.draw += draw
        self.used += used
        self.unmet += demand - used
        self.check()
        return air, draw, used, demand - used

    def check(self):
        c = self.cfg
        expected = c.initial_do * c.water_l + self.air + self.draw * c.efficiency - self.used
        if (min(self.water, self.stock) < 0 or
                not isclose(self.water, expected, abs_tol=1e-6) or
                not isclose(self.stock + self.draw, c.reserve_mg, abs_tol=1e-6)):
            raise ArithmeticError('oxygen balance')
