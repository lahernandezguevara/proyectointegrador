"""Small, guarded entry point for a future AirGeoMX experimental section.

This module is not imported by the existing app. It accepts only RAMA inputs
for station/date combinations represented in the frozen 2023 external support.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


GAS_COLUMNS = ("O3_ppm", "CO_ppm", "NO2_ppm", "SO2_ppm")
TARGETS = {"PM2.5": "PM25", "PM10": "PM10"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ExperimentalParticulateEstimator:
    """Loads validation-locked models and validates inputs before estimating."""

    def __init__(self, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parents[1]
        self.model_dir = self.base_dir / "modelos"
        self.station_file = self.base_dir / "datos" / "estaciones_rama_incluidas.csv"
        self.support_file = self.base_dir / "config" / "soporte_estaciones_externas_2023.json"
        self.hash_file = self.model_dir / "hashes_modelos_congelados.json"
        self.support = json.loads(self.support_file.read_text(encoding="utf-8"))
        self.hashes = json.loads(self.hash_file.read_text(encoding="utf-8"))
        self.stations = pd.read_csv(self.station_file).set_index("station_code")
        self.bundles: dict[str, dict] = {}
        for target, short in TARGETS.items():
            filename = f"modelo_seleccionado_{short}_2022_2023.joblib"
            model_path = self.model_dir / filename
            expected_hash = self.hashes["artifacts_sha256"].get(filename)
            if not expected_hash or _sha256(model_path) != expected_hash:
                raise ValueError(f"Missing or changed model artifact: {filename}")
            bundle = joblib.load(model_path)
            if bundle["frozen_preselection_sha256"] != self.support["preselection_sha256"]:
                raise ValueError(f"The support registry and model version differ for {target}.")
            self.bundles[target] = bundle

    def estimate(
        self,
        target: str,
        station_code: str,
        fecha: str | date,
        hora_original: int,
        concentrations_ppm: dict[str, float],
    ) -> dict:
        """Estimate same-hour PM from four same-hour RAMA gas concentrations.

        `concentrations_ppm` must contain exactly O3_ppm, CO_ppm, NO2_ppm and
        SO2_ppm. Missing values are an abstention; they are never imputed.
        """
        if target not in TARGETS:
            raise ValueError("target must be PM2.5 or PM10")
        station_code = str(station_code).strip().upper()
        if station_code not in self.stations.index:
            raise ValueError(f"Station {station_code!r} has no approved coordinate in this experiment.")
        supported = {
            item["station_code"]
            for item in self.support["station_support_by_target"][target]
        }
        if station_code not in supported:
            raise ValueError(f"Station {station_code} has no complete-case external 2023 validation for {target}.")
        if isinstance(fecha, date):
            date_obj = fecha
        else:
            try:
                date_obj = date.fromisoformat(str(fecha))
            except ValueError as exc:
                raise ValueError("fecha must use YYYY-MM-DD") from exc
        if date_obj.year != 2023:
            raise ValueError("This prototype adapter is validated only for the 2023 external evaluation period.")
        if isinstance(hora_original, bool) or int(hora_original) != hora_original or not 1 <= int(hora_original) <= 24:
            raise ValueError("hora_original must preserve a RAMA source label from 1 through 24")
        if set(concentrations_ppm) != set(GAS_COLUMNS):
            raise ValueError(f"Provide exactly these same-hour inputs in ppm: {', '.join(GAS_COLUMNS)}")
        values = {}
        for column in GAS_COLUMNS:
            try:
                value = float(concentrations_ppm[column])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{column} must be numeric and present; no imputation is applied") from exc
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{column} must be finite and nonnegative")
            values[column] = value

        station = self.stations.loc[station_code]
        if not bool(station["point_inside_84_geometry"]):
            raise ValueError(f"Station {station_code} is outside the approved study geometry.")
        row = {
            "station_code": station_code,
            "station_id": f"RAMA:{station_code}",
            "fecha": date_obj.isoformat(),
            "hora_original": int(hora_original),
            "lat": float(station["lat"]),
            "lon": float(station["lon"]),
            **values,
        }
        hour_angle = 2 * np.pi * (int(hora_original) - 1) / 24.0
        month_angle = 2 * np.pi * (date_obj.month - 1) / 12.0
        row["hour_sin"] = float(np.sin(hour_angle))
        row["hour_cos"] = float(np.cos(hour_angle))
        row["month_sin"] = float(np.sin(month_angle))
        row["month_cos"] = float(np.cos(month_angle))
        row["month"] = date_obj.month
        bundle = self.bundles[target]
        if bundle["estimator"] is None:
            raise ValueError("The validation-selected artifact is a baseline, not a fitted estimator.")
        estimate = float(bundle["estimator"].predict(pd.DataFrame([row]))[0])
        if not math.isfinite(estimate) or estimate < 0:
            raise ValueError("Model returned an invalid or negative value; abstain without clipping.")
        return {
            "target": target,
            "value": estimate,
            "unit": "µg/m³",
            "label": "estimación experimental",
            "scope": "same-hour RAMA estimate; not a future forecast",
            "station_code": station_code,
            "fecha": date_obj.isoformat(),
            "hora_original": int(hora_original),
            "model": bundle["model_name"],
            "feature_set": bundle["feature_set"],
            "high_concentration_training_p90_ug_m3": float(bundle["high_threshold_train_p90"]),
            "warning": "The 2023 external evaluation showed underestimation in high observed concentrations; no prediction interval is calibrated.",
        }

