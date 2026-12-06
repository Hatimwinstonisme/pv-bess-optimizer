"""Scenario parameters for the PV + BESS study.

Every default is an assumption meant to be challenged: change it in one place,
re-run, and the whole analysis follows.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from math import sqrt


@dataclass
class Site:
    name: str = "Andalousie (proche détroit)"
    lat: float = 37.39
    lon: float = -5.98
    year: int = 2023  # PVGIS 5.3 covers 2005-2023; OMIE prices for the same year


@dataclass
class PVPlant:
    peak_mw: float = 10.0       # DC peak power (MWc)
    tilt_deg: float = 30.0
    azimuth_deg: float = 0.0    # PVGIS convention: 0 = south
    system_loss_pct: float = 14.0


@dataclass
class Grid:
    export_limit_mw: float = 7.0       # point-of-interconnection limit (AC)
    allow_grid_charging: bool = False  # True = battery may buy from the grid


@dataclass
class Battery:
    power_mw: float = 5.0
    duration_h: float = 2.0
    roundtrip_eff: float = 0.88
    soc_min: float = 0.05
    soc_max: float = 0.95
    degradation_cost_eur_mwh: float = 5.0  # wear cost per MWh discharged

    @property
    def energy_mwh(self) -> float:
        return self.power_mw * self.duration_h

    @property
    def eta(self) -> float:
        """One-way efficiency (charge = discharge = sqrt(round trip))."""
        return sqrt(self.roundtrip_eff)


@dataclass
class Economics:
    capex_energy_eur_kwh: float = 180.0  # cells, racks, containers
    capex_power_eur_kw: float = 80.0     # PCS, transformer, grid connection share
    opex_pct_capex: float = 1.5          # % of CAPEX per year
    lifetime_years: int = 15
    discount_rate: float = 0.07
    capacity_fade_per_year: float = 0.02  # revenue decays with usable capacity
    price_escalation_per_year: float = 0.0


@dataclass
class Scenario:
    site: Site = field(default_factory=Site)
    pv: PVPlant = field(default_factory=PVPlant)
    grid: Grid = field(default_factory=Grid)
    battery: Battery = field(default_factory=Battery)
    economics: Economics = field(default_factory=Economics)

    def to_dict(self) -> dict:
        return asdict(self)
