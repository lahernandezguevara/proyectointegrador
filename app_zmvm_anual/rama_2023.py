"""RAMA 2023 query, analysis and frozen particulate-model integration.

The prepared RAMA table is kept separate from the older annual SQLite and
SINAICA samples. No target value is passed to the prediction adapter.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
EXPERIMENT_DIR = PROJECT_DIR / "desarrollo_modelo_particulas_2022_2023_2026-12-10"
DATA_DIR = EXPERIMENT_DIR / "datos"
RESULTS_DIR = EXPERIMENT_DIR / "resultados"
PLOTS_DIR = EXPERIMENT_DIR / "graficas"
DATA_FILE = DATA_DIR / "rama_2023_externo.csv"
EXPECTED_DATA_SHA256 = "42d9ee3048ea70c327421cffe67e000ab8663ca87bffba709876d87f235e6779"
LEVELS_FILE = APP_DIR / "config" / "niveles_concentracion_rama_2023.json"
HYBRID_DIR = PROJECT_DIR / "fase_ampliacion_RAMA_2022_2023_2026-12-16" / "modelos_hibridos_v1"
HYBRID_RESULTS = HYBRID_DIR / "resultados"
HYBRID_MODELS = HYBRID_DIR / "modelos"
HYBRID_POLICY_FILE = HYBRID_RESULTS / "seleccion_hibrido_sin_meteo_2022.json"
HYBRID_MODEL_MANIFEST = HYBRID_RESULTS / "manifiesto_modelos_experimentales.json"
HYBRID_SUPPORT_FILE = PROJECT_DIR / "evaluacion_espaciotemporal_viabilidad_2026-12-16_v1" / "resultados" / "soporte_por_estacion_2022.csv"
HYBRID_IDW_K = 5
HYBRID_IDW_MIN_DONORS = 3
HYBRID_IDW_RADIUS_KM = 22.65270874833184
HYBRID_IDW_POWER = 2
HYBRID_HELDOUT_STATIONS = {"ACO", "AJM", "ATI", "BJU", "FAC", "MON", "SAG", "TLI"}

POLLUTANTS = {
    "O3": {"name": "Ozono", "column": "O3_ppm", "unit": "ppm", "published_unit": "ppb", "display": "O₃"},
    "CO": {"name": "Monóxido de carbono", "column": "CO_ppm", "unit": "ppm", "published_unit": "ppm", "display": "CO"},
    "NO2": {"name": "Dióxido de nitrógeno", "column": "NO2_ppm", "unit": "ppm", "published_unit": "ppb", "display": "NO₂"},
    "SO2": {"name": "Dióxido de azufre", "column": "SO2_ppm", "unit": "ppm", "published_unit": "ppb", "display": "SO₂"},
    "PM2.5": {"name": "Partículas PM2.5", "column": "PM25_ug_m3", "unit": "µg/m³", "published_unit": "µg/m³", "display": "PM2.5"},
    "PM10": {"name": "Partículas PM10", "column": "PM10_ug_m3", "unit": "µg/m³", "published_unit": "µg/m³", "display": "PM10"},
}
GAS_COLUMNS = ("O3_ppm", "CO_ppm", "NO2_ppm", "SO2_ppm")
GAS_LABELS = {
    "O3_ppm": "ozono (O₃)", "CO_ppm": "monóxido de carbono (CO)",
    "NO2_ppm": "dióxido de nitrógeno (NO₂)", "SO2_ppm": "dióxido de azufre (SO₂)",
}
TARGETS = {"PM2.5": "PM25_ug_m3", "PM10": "PM10_ug_m3"}
METRIC_FILES = {
    "valid_global": "metricas_validacion_2022_globales.csv",
    "valid_by_station": "metricas_validacion_2022_por_estacion.csv",
    "valid_by_month": "metricas_validacion_2022_por_mes.csv",
    "valid_high": "metricas_validacion_2022_concentraciones_altas.csv",
    "valid_ablation": "comparacion_AB_C_validacion_2022.csv",
    "external_global": "metricas_externas_2023_globales.csv",
    "external_by_station": "metricas_externas_2023_por_estacion.csv",
    "external_by_month": "metricas_externas_2023_por_mes.csv",
    "external_high": "metricas_externas_2023_concentraciones_altas.csv",
    "external_ablation": "comparacion_AB_C_externa_2023.csv",
    "negative_summary": "resumen_estimaciones_negativas_externas_2023.csv",
    "abstention_coverage": "cobertura_abstenciones_externas_2023.csv",
}
PLOT_FILES = {
    "PM2.5": ("observado_estimado_externo_2023_PM25.png", "mae_mensual_externo_2023_PM25.png"),
    "PM10": ("observado_estimado_externo_2023_PM10.png", "mae_mensual_externo_2023_PM10.png"),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _spanish_estimator_error(error: Exception) -> str:
    message = str(error)
    if "Model returned an invalid or negative value" in message:
        return "El modelo produjo una concentración negativa o no válida. No se recortó a cero; no se puede realizar la estimación."
    if "must be finite and nonnegative" in message:
        code = message.split(" ", 1)[0]
        return "La medición de " + GAS_LABELS.get(code, "un gas") + " no es válida o es negativa; no se puede realizar la estimación."
    if "must be numeric and present" in message:
        code = message.split(" ", 1)[0]
        return "Falta una medición válida de " + GAS_LABELS.get(code, "un gas") + "; no se imputan datos."
    if "Provide exactly these same-hour inputs" in message:
        return "El modelo requiere O₃, CO, NO₂ y SO₂ de la misma etiqueta horaria, expresados en ppm."
    if "outside the approved study geometry" in message:
        return "La estación está fuera de la geometría de estudio aprobada."
    if "no approved coordinate" in message:
        return "La estación no tiene coordenadas aprobadas para esta evaluación."
    if "validated only for the 2023 external evaluation period" in message:
        return "La estimación está limitada al periodo de evaluación externa de 2023."
    if "hora_original must preserve" in message:
        return "La etiqueta HORA debe conservar un valor RAMA entre 1 y 24."
    return "No se pudo producir una estimación válida con estas entradas. Revisa la estación, la fecha y los cuatro gases."


def _csv_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = []
        for record in csv.DictReader(stream):
            row: dict[str, Any] = {}
            for key, value in record.items():
                if value == "":
                    row[key] = None
                    continue
                try:
                    if key in {"target", "model", "feature_set", "candidate_id", "evaluation_scope", "role", "station_id", "station_code", "selection_use"}:
                        row[key] = value
                    else:
                        row[key] = float(value) if any(ch in value for ch in ".eE") else int(value)
                except (TypeError, ValueError):
                    row[key] = value
            rows.append(row)
        return rows


class Rama2023:
    """Read-only query service for the prepared official RAMA 2023 data."""

    def __init__(self) -> None:
        if not DATA_FILE.is_file():
            raise FileNotFoundError(f"Falta la base preparada RAMA 2023: {DATA_FILE}")
        actual_hash = _sha256(DATA_FILE)
        if actual_hash != EXPECTED_DATA_SHA256:
            raise ValueError("El hash de rama_2023_externo.csv no coincide con el manifiesto congelado.")
        self.concentration_levels = json.loads(LEVELS_FILE.read_text(encoding="utf-8"))
        if self.concentration_levels.get("source_sha256") != EXPECTED_DATA_SHA256:
            raise ValueError("Los niveles de concentración no corresponden a la fuente RAMA fijada.")
        usecols = [
            "fecha", "hora_original", "station_code", "station_id", "station_name",
            "municipality", "state", "lat", "lon", "point_inside_84_geometry",
            *[item["column"] for item in POLLUTANTS.values()], "source_system", "year",
        ]
        self.frame = pd.read_csv(DATA_FILE, usecols=usecols, low_memory=False)
        self.frame["fecha"] = pd.to_datetime(self.frame["fecha"], format="%Y-%m-%d", errors="raise")
        self.frame["hora_original"] = self.frame["hora_original"].astype("int8")
        self.frame["station_code"] = self.frame["station_code"].astype("string")
        if len(self.frame) != 32 * 8760:
            raise ValueError("La tabla RAMA 2023 no contiene exactamente 32 × 8,760 claves estación-hora.")
        if set(self.frame["source_system"].dropna()) != {"RAMA"} or set(self.frame["year"].dropna()) != {2023}:
            raise ValueError("La tabla contiene una fuente o año distinto de RAMA 2023.")
        if self.frame["fecha"].min().date() != date(2023, 1, 1) or self.frame["fecha"].max().date() != date(2023, 12, 31):
            raise ValueError("El periodo RAMA preparado no cubre el año civil 2023 completo.")
        if not self.frame["hora_original"].between(1, 24).all():
            raise ValueError("Las etiquetas HORA deben conservar los valores RAMA de 1 a 24.")
        if self.frame.duplicated(["station_code", "fecha", "hora_original"]).any():
            raise ValueError("Hay claves RAMA estación-fecha-hora duplicadas.")
        if not self.frame["point_inside_84_geometry"].astype(str).str.lower().eq("true").all():
            raise ValueError("La tabla incluye estaciones sin pertenencia territorial respaldada.")
        self.frame = self.frame.sort_values(["station_code", "fecha", "hora_original"], ignore_index=True)
        self.station_rows = self.frame.drop_duplicates("station_code").set_index("station_code")
        self.station_codes = set(self.station_rows.index.astype(str))
        if len(self.station_codes) != 32:
            raise ValueError("El catálogo RAMA territorial debe contener 32 estaciones.")
        self.station_counts = self.frame.groupby("station_code", sort=True)[
            [item["column"] for item in POLLUTANTS.values()]
        ].count()
        self.support = json.loads((EXPERIMENT_DIR / "config" / "soporte_estaciones_externas_2023.json").read_text(encoding="utf-8"))
        self.support_by_target = {
            target: {item["station_code"] for item in entries}
            for target, entries in self.support["station_support_by_target"].items()
        }
        self._analysis_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.adapter = self._load_adapter()
        self._evaluation = self._load_evaluation()
        self._load_hybrid_assets()

    def _load_hybrid_assets(self) -> None:
        for path in (HYBRID_POLICY_FILE, HYBRID_MODEL_MANIFEST, HYBRID_SUPPORT_FILE):
            if not path.is_file():
                raise FileNotFoundError(f"Falta un artefacto requerido del híbrido experimental: {path}")
        self.hybrid_policy = {row["target"]: row for row in json.loads(HYBRID_POLICY_FILE.read_text(encoding="utf-8"))}
        if set(self.hybrid_policy) != set(TARGETS):
            raise ValueError("La política híbrida no incluye ambos objetivos de partículas.")
        manifest = json.loads(HYBRID_MODEL_MANIFEST.read_text(encoding="utf-8"))
        artifacts = {Path(row["path"]).name: row for row in manifest.get("artifacts", [])}
        self.hybrid_models: dict[str, dict[str, dict[str, Any]]] = {target: {} for target in TARGETS}
        for target, prefix in (("PM2.5", "PM25"), ("PM10", "PM10")):
            for method in ("gas4", "gas4_other_particle"):
                filename = f"{prefix}_{method}_train2022jan_oct19.joblib"
                entry = artifacts.get(filename)
                path = HYBRID_MODELS / filename
                if entry is None or not path.is_file() or path.stat().st_size != int(entry["bytes"]):
                    raise ValueError(f"Falta o no coincide el tamaño del modelo híbrido: {filename}")
                if _sha256(path) != entry["sha256"]:
                    raise ValueError(f"El SHA-256 del modelo híbrido no coincide: {filename}")
                bundle = joblib.load(path)
                if bundle.get("target") != target or not isinstance(bundle.get("features"), list):
                    raise ValueError(f"El contenido no corresponde al modelo híbrido {target}/{method}.")
                self.hybrid_models[target][method] = bundle
        geometry = pd.read_csv(HYBRID_SUPPORT_FILE, encoding="utf-8-sig")
        if geometry.station_code.astype(str).duplicated().any():
            raise ValueError("La tabla de soporte espacial 2022 tiene códigos duplicados.")
        if set(geometry.station_code.astype(str)) != self.station_codes:
            raise ValueError("El soporte espacial 2022 no coincide con las 32 estaciones RAMA.")
        self.hybrid_spatial_support = dict(zip(geometry.station_code.astype(str),
                                               geometry.spatial_support.astype(str).str.lower().eq("true")))
        self.hybrid_development_stations = self.station_codes - HYBRID_HELDOUT_STATIONS
        self.hybrid_external_metrics = _csv_records(HYBRID_RESULTS / "metricas_hibrido_sin_meteo_2023_una_vez.csv")
        self.hybrid_validation_metrics = _csv_records(HYBRID_RESULTS / "metricas_hibrido_sin_meteo_2022.csv")
        self.hybrid_missing_coverage = _csv_records(HYBRID_RESULTS / "cobertura_hibrido_sin_meteo_2023.csv")
        self.hybrid_rolling_metrics = _csv_records(HYBRID_RESULTS / "validacion_temporal_origen_movil_2022.csv")
        self.hybrid_forward_metrics = _csv_records(HYBRID_RESULTS / "validacion_temporal_forward_2022.csv")

    def _load_adapter(self):
        adapter_path = EXPERIMENT_DIR / "src" / "estimacion_experimental.py"
        spec = importlib.util.spec_from_file_location("airgeomx_frozen_estimator", adapter_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"No se pudo cargar el adaptador congelado: {adapter_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.ExperimentalParticulateEstimator(EXPERIMENT_DIR)

    def _load_evaluation(self) -> dict[str, Any]:
        out = {key: _csv_records(RESULTS_DIR / filename) for key, filename in METRIC_FILES.items()}
        out["selection_2022"] = json.loads((RESULTS_DIR / "seleccion_validacion_2022.json").read_text(encoding="utf-8"))
        out["plots"] = {
            target: [f"/api/particles/plot/{name}" for name in names]
            for target, names in PLOT_FILES.items()
        }
        out["manifest"] = {
            "period_external": "2023-01-01 a 2023-12-31",
            "period_validation": "2022-08-08 a 2022-10-19; sin usar el bloque de prueba 2022 previamente examinado",
            "selected_by": "validación temporal RAMA 2022",
            "negative_values_in_global_metrics": True,
        }
        return out

    def _validate_filter(self, station: str, period: str, date_text: str) -> tuple[str, str, date]:
        station = str(station or "ALL").upper()
        if station != "ALL" and station not in self.station_codes:
            raise ValueError("Estación RAMA no reconocida o sin ubicación respaldada.")
        period = str(period or "year").lower()
        if period not in {"day", "month", "year"}:
            raise ValueError("Periodo inválido; usa día, mes o año.")
        try:
            selected_date = date.fromisoformat(str(date_text or "2023-01-01"))
        except ValueError as exc:
            raise ValueError("La fecha debe tener formato AAAA-MM-DD.") from exc
        if selected_date.year != 2023:
            raise ValueError("La consulta RAMA de esta integración está limitada a 2023.")
        return station, period, selected_date

    def _period_frame(self, station: str, period: str, selected_date: date) -> pd.DataFrame:
        dates = self.frame["fecha"]
        mask = dates.dt.year.eq(2023)
        if period == "month":
            mask &= dates.dt.month.eq(selected_date.month)
        elif period == "day":
            mask &= dates.dt.date.eq(selected_date)
        data = self.frame.loc[mask]
        if station != "ALL":
            data = data.loc[data["station_code"].eq(station)]
        return data

    def concentration_level(self, pollutant: str, value: Any) -> dict[str, Any] | None:
        pollutant = str(pollutant).upper()
        number = _finite(value)
        if pollutant not in POLLUTANTS or number is None or number < 0:
            return None
        ref = self.concentration_levels["levels"][pollutant]
        if number <= ref["p33_33"]:
            level, label = "low", "Bajo"
        elif number <= ref["p66_67"]:
            level, label = "medium", "Medio"
        else:
            level, label = "high", "Alto"
        return {"level": level, "label": label, "source": "Distribución RAMA 2023",
                "p33_33": ref["p33_33"], "p66_67": ref["p66_67"], "unit": POLLUTANTS[pollutant]["unit"]}

    def catalog(self) -> dict[str, Any]:
        pollutants = []
        for code, meta in POLLUTANTS.items():
            col = meta["column"]
            available = self.frame.loc[self.frame[col].notna(), "station_code"].drop_duplicates().astype(str).sort_values().tolist()
            count = int(self.frame[col].notna().sum())
            expected = int(len(self.frame))
            pollutants.append({
                "code": code, "name": meta["name"], "display": meta["display"], "unit": meta["unit"],
                "published_unit": meta["published_unit"], "source": "RAMA 2023", "start_date": "2023-01-01",
                "concentration_levels": self.concentration_levels["levels"][code],
                "end_date": "2023-12-31", "observed_count": count, "missing_count": expected - count,
                "expected_count": expected, "station_count": len(available), "stations": available,
            })
        stations = []
        for code, row in self.station_rows.iterrows():
            stations.append({
                "code": str(code), "id": str(row["station_id"]), "name": str(row["station_name"]),
                "municipality": str(row["municipality"]), "state": str(row["state"]),
                "lat": float(row["lat"]), "lon": float(row["lon"]),
                "available": {pollutant: int(self.station_counts.loc[code, meta["column"]]) > 0
                              for pollutant, meta in POLLUTANTS.items()},
                "observed_count": {pollutant: int(self.station_counts.loc[code, meta["column"]])
                                   for pollutant, meta in POLLUTANTS.items()},
            })
        return {
            "source": "RAMA", "year": 2023, "hour_convention": "Etiqueta RAMA HORA 1–24 conservada; no convertida.",
            "data_sha256": EXPECTED_DATA_SHA256, "stations": stations, "pollutants": pollutants,
        }

    def availability(self, pollutant: str, period: str = "year") -> dict[str, Any]:
        """Summarize recorded RAMA values by station; this is not spatial coverage."""
        pollutant = str(pollutant).upper()
        if pollutant not in POLLUTANTS:
            raise ValueError("Contaminante RAMA no reconocido.")
        period = str(period or "year")
        if period == "year":
            selected_date = date(2023, 1, 1)
            period_frame = self._period_frame("ALL", "year", selected_date)
            period_label = "Año 2023"
        elif len(period) == 7 and period.startswith("2023-"):
            try:
                selected_date = date.fromisoformat(period + "-01")
            except ValueError as exc:
                raise ValueError("Mes inválido; elige un mes de 2023.") from exc
            period_frame = self._period_frame("ALL", "month", selected_date)
            period_label = f"{selected_date:%Y-%m}"
        else:
            raise ValueError("El periodo debe ser year o un mes 2023-MM.")
        column = POLLUTANTS[pollutant]["column"]
        grouped = {str(code): group for code, group in period_frame.groupby("station_code", sort=True)}
        rows = []
        for code in sorted(self.station_codes):
            group = grouped.get(str(code))
            values = group[column] if group is not None else pd.Series(dtype="float64")
            expected = int(len(group)) if group is not None else 0
            recorded = int(values.notna().sum())
            negative = int(values.lt(0).sum())
            station = self.station_rows.loc[code]
            rows.append({
                "station": str(code), "station_name": str(station["station_name"]),
                "municipality": str(station["municipality"]), "recorded_count": recorded,
                "nonnegative_count": int(values.ge(0).sum()), "negative_count": negative,
                "missing_count": expected - recorded, "expected_count": expected,
                "availability_pct": 100.0 * recorded / expected if expected else None,
            })
        expected_total = sum(row["expected_count"] for row in rows)
        recorded_total = sum(row["recorded_count"] for row in rows)
        return {
            "source": "RAMA 2023", "pollutant": pollutant, "unit": POLLUTANTS[pollutant]["unit"],
            "period": period, "period_label": period_label, "station_count": len(rows),
            "recorded_count": recorded_total, "missing_count": expected_total - recorded_total,
            "expected_count": expected_total,
            "availability_pct": 100.0 * recorded_total / expected_total if expected_total else None,
            "definition": "Celdas horarias RAMA no nulas / etiquetas horarias esperadas por estación. Los negativos se cuentan como registros y se señalan aparte.",
            "spatial_scope": "Resumen por estación; no mide soporte geométrico, área municipal ni superficie territorial.",
            "stations": rows,
        }

    def series(self, pollutant: str, station: str, period: str, date_text: str) -> dict[str, Any]:
        pollutant = str(pollutant).upper()
        if pollutant not in POLLUTANTS:
            raise ValueError("Contaminante no reconocido.")
        station, period, selected_date = self._validate_filter(station, period, date_text)
        if station == "ALL":
            raise ValueError("Elige una estación para consultar su serie.")
        meta = POLLUTANTS[pollutant]
        data = self._period_frame(station, period, selected_date)
        by_key = {(row.fecha.date(), int(row.hora_original)): _finite(getattr(row, meta["column"]))
                  for row in data.itertuples(index=False)}
        if period == "day":
            start_day = selected_date
            end_day = selected_date
        elif period == "month":
            start_day = selected_date.replace(day=1)
            next_month = date(start_day.year + (start_day.month == 12), 1 if start_day.month == 12 else start_day.month + 1, 1)
            end_day = next_month - timedelta(days=1)
        else:
            start_day, end_day = date(2023, 1, 1), date(2023, 12, 31)
        points = []
        current = start_day
        while current <= end_day:
            for original_hour in range(1, 25):
                value = by_key.get((current, original_hour))
                points.append({"date": current.isoformat(), "hora_original": original_hour, "value": value,
                               "unit": meta["unit"], "has_measurement": value is not None})
            current += timedelta(days=1)
        observed = sum(point["has_measurement"] for point in points)
        return {
            "source": "RAMA 2023", "pollutant": pollutant, "name": meta["name"], "unit": meta["unit"],
            "published_unit": meta["published_unit"], "station": station, "period": period,
            "period_start": start_day.isoformat(), "period_end": end_day.isoformat(),
            "hour_convention": "HORA 1–24 de la hoja RAMA, conservada literalmente.",
            "expected_count": len(points), "observed_count": observed, "missing_count": len(points) - observed,
            "points": points,
        }

    def _analysis_base(self, station: str, period: str, selected_date: date) -> pd.DataFrame:
        cache_key = (station, period, selected_date.isoformat())
        cached = self._analysis_cache.get(cache_key)
        if cached is None:
            data = self._period_frame(station, period, selected_date)
            columns = {code: meta["column"] for code, meta in POLLUTANTS.items()}
            values = data[list(columns.values())].rename(columns={v: k for k, v in columns.items()})
            numeric = values.apply(pd.to_numeric, errors="coerce")
            expected = len(data)
            descriptive = []
            for code, meta in POLLUTANTS.items():
                series = numeric[code].dropna()
                descriptive.append({
                    "pollutant": code, "name": meta["name"], "unit": meta["unit"],
                    "observed_count": int(series.size), "missing_count": int(expected - series.size),
                    "expected_count": int(expected), "availability_pct": (100.0 * series.size / expected if expected else None),
                    "min": _finite(series.min()) if len(series) else None,
                    "q25": _finite(series.quantile(.25)) if len(series) else None,
                    "median": _finite(series.median()) if len(series) else None,
                    "mean": _finite(series.mean()) if len(series) else None,
                    "q75": _finite(series.quantile(.75)) if len(series) else None,
                    "max": _finite(series.max()) if len(series) else None,
                    "std": _finite(series.std()) if len(series) > 1 else None,
                })
            pearson = numeric.corr(method="pearson", min_periods=2)
            # Rank each pair after pairwise deletion so the displayed n and
            # Spearman coefficient use exactly the same observations.
            spearman = pd.DataFrame(np.nan, index=numeric.columns, columns=numeric.columns)
            counts = {}
            for left in numeric.columns:
                counts[left] = {}
                for right in numeric.columns:
                    paired = numeric[[left, right]].dropna()
                    counts[left][right] = int(len(paired))
                    if left == right:
                        spearman.loc[left, right] = 1.0 if len(paired) else np.nan
                    elif left < right and len(paired) >= 2:
                        coefficient = spearmanr(paired[left], paired[right]).statistic
                        spearman.loc[left, right] = coefficient
                        spearman.loc[right, left] = coefficient
            cached = {"values": numeric, "descriptive": descriptive,
                      "pearson": pearson, "spearman": spearman, "counts": counts,
                      "expected": int(expected), "period_rows": int(len(numeric))}
            if len(self._analysis_cache) >= 4:
                self._analysis_cache.pop(next(iter(self._analysis_cache)))
            self._analysis_cache[cache_key] = cached
        return cached

    def analysis(self, station: str, period: str, date_text: str, x: str, y: str) -> dict[str, Any]:
        station, period, selected_date = self._validate_filter(station, period, date_text)
        x, y = str(x).upper(), str(y).upper()
        if x not in POLLUTANTS or y not in POLLUTANTS or x == y:
            raise ValueError("Elige dos contaminantes diferentes para la dispersión.")
        data = self._analysis_base(station, period, selected_date)
        values = data["values"]
        complete = values[[x, y]].dropna()
        n = len(complete)
        max_points = 1500
        if n > max_points:
            stride = math.ceil(n / max_points)
            sample = complete.iloc[::stride]
        else:
            sample = complete
        pearson = data["pearson"].to_dict()
        spearman = data["spearman"].to_dict()
        return {
            "source": "RAMA 2023", "station": station, "period": period,
            "period_date": selected_date.isoformat(), "expected_count": data["expected"],
            "rows_in_filter": data["period_rows"], "descriptive": data["descriptive"],
            "pearson": {a: {b: _finite(v) for b, v in row.items()} for a, row in pearson.items()},
            "spearman": {a: {b: _finite(v) for b, v in row.items()} for a, row in spearman.items()},
            "pair_counts": data["counts"], "scatter": {
                "x": x, "y": y, "x_unit": POLLUTANTS[x]["unit"], "y_unit": POLLUTANTS[y]["unit"],
                "n_complete": n, "n_displayed": int(len(sample)),
                "points": [{"x": float(a), "y": float(b)} for a, b in sample.itertuples(index=False, name=None)],
            },
        }

    def estimate(self, target: str, station: str, date_text: str, hour: int) -> dict[str, Any]:
        target = str(target)
        station, period, selected_date = self._validate_filter(station, "day", date_text)
        if target not in TARGETS:
            raise ValueError("Elige PM2.5 o PM10.")
        if isinstance(hour, bool) or int(hour) != hour or not 1 <= int(hour) <= 24:
            raise ValueError("La etiqueta horaria debe ser un valor RAMA entre 1 y 24.")
        if station == "ALL":
            raise ValueError("Elige una estación RAMA.")
        matches = self.frame.loc[
            self.frame["station_code"].eq(station)
            & self.frame["fecha"].eq(pd.Timestamp(selected_date))
            & self.frame["hora_original"].eq(int(hour))
        ]
        if len(matches) != 1:
            raise ValueError("No existe una única fila RAMA para esa estación, fecha y etiqueta horaria.")
        row = matches.iloc[0]
        target_column = TARGETS[target]
        observed = _finite(row[target_column])
        gases = {column: _finite(row[column]) for column in GAS_COLUMNS}
        station_info = self.station_rows.loc[station]
        output = {
            "source": "RAMA 2023", "target": target, "unit": "µg/m³", "station": station,
            "station_name": str(station_info["station_name"]), "fecha": selected_date.isoformat(),
            "hora_original": int(hour), "observed": observed,
            "observed_unit": "µg/m³", "observed_label": "Medición observada RAMA" if observed is not None else "Sin medición observada",
            "observed_level": self.concentration_level(target, observed), "estimate_level": None,
            "inputs": {"source": "RAMA 2023", "unit": "ppm", "values": gases},
            "status": "abstained", "estimate": None, "reason": None,
        }
        if station not in self.support_by_target[target]:
            output["reason"] = "Esta estación no cuenta con validación externa completa para el contaminante seleccionado."
            return output
        missing = [column for column, value in gases.items() if value is None]
        if missing:
            labels = [GAS_LABELS[column] for column in missing]
            output["reason"] = "Faltan mediciones simultáneas de " + ", ".join(labels) + "; no se imputan valores."
            return output
        negative = [column for column, value in gases.items() if value < 0]
        if negative:
            labels = [GAS_LABELS[column] for column in negative]
            output["reason"] = "La medición de " + ", ".join(labels) + " es negativa; no se puede realizar la estimación."
            return output
        try:
            prediction = self.adapter.estimate(target, station, selected_date.isoformat(), int(hour), gases)
        except (ValueError, TypeError, KeyError) as exc:
            output["reason"] = _spanish_estimator_error(exc)
            return output
        output.update({
            "status": "estimated", "estimate": float(prediction["value"]),
            "estimate_level": self.concentration_level(target, prediction["value"]),
            "model": prediction["model"], "feature_set": prediction["feature_set"],
            "model_version": "lineal C · seleccionado en validación 2022 · externo RAMA 2023",
            "training_p90_high_threshold_ug_m3": prediction["high_concentration_training_p90_ug_m3"],
            "warning": "La evaluación externa de 2023 mostró subestimación en concentraciones altas; no hay intervalos de predicción calibrados.",
            "scope": "Misma etiqueta horaria RAMA; no es un pronóstico futuro.",
        })
        return output

    @staticmethod
    def _hybrid_haversine_km(lon: float, lat: float, others: np.ndarray) -> np.ndarray:
        lon1, lat1 = np.radians(lon), np.radians(lat)
        lon2, lat2 = np.radians(others[:, 0]), np.radians(others[:, 1])
        hav = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))

    def _hybrid_idw(self, target: str, station: str, selected_date: date, hour: int) -> dict[str, Any] | None:
        if not self.hybrid_spatial_support.get(station, False):
            return None
        target_column = TARGETS[target]
        rows = self.frame.loc[
            self.frame["fecha"].eq(pd.Timestamp(selected_date))
            & self.frame["hora_original"].eq(int(hour))
        ].set_index("station_code", drop=False)
        candidates = []
        for code in sorted(self.hybrid_development_stations):
            if code == station or code not in rows.index:
                continue
            value = _finite(rows.loc[code, target_column])
            if value is None or value < 0:
                continue
            info = self.station_rows.loc[code]
            candidates.append((code, float(info["lon"]), float(info["lat"]), value))
        if len(candidates) < HYBRID_IDW_MIN_DONORS:
            return None
        coords = np.asarray([[entry[1], entry[2]] for entry in candidates], dtype=float)
        distances = self._hybrid_haversine_km(
            float(self.station_rows.loc[station, "lon"]), float(self.station_rows.loc[station, "lat"]), coords
        )
        ordered = sorted(zip(distances.tolist(), candidates), key=lambda item: item[0])
        selected = [(distance, item) for distance, item in ordered if distance <= HYBRID_IDW_RADIUS_KM][:HYBRID_IDW_K]
        if len(selected) < HYBRID_IDW_MIN_DONORS:
            return None
        raw_weights = [1 / max(distance, 1e-6) ** HYBRID_IDW_POWER for distance, _ in selected]
        weight_sum = sum(raw_weights)
        donors = []
        for (distance, item), raw_weight in zip(selected, raw_weights):
            donors.append({"station": item[0], "value": item[3], "distance_km": float(distance),
                           "weight": float(raw_weight / weight_sum)})
        estimate = sum(item["value"] * item["weight"] for item in donors)
        return {"estimate": float(estimate), "donors": donors,
                "predictors": ["PM observada a la misma HORA en estaciones RAMA de desarrollo"]}

    def hybrid_estimate(self, target: str, station: str, date_text: str, hour: int) -> dict[str, Any]:
        target = str(target)
        station, _, selected_date = self._validate_filter(station, "day", date_text)
        if target not in TARGETS:
            raise ValueError("Elige PM2.5 o PM10.")
        if isinstance(hour, bool) or int(hour) != hour or not 1 <= int(hour) <= 24:
            raise ValueError("La etiqueta horaria debe ser un valor RAMA entre 1 y 24.")
        if station == "ALL":
            raise ValueError("Elige una estación RAMA.")
        match = self.frame.loc[
            self.frame.station_code.eq(station)
            & self.frame.fecha.eq(pd.Timestamp(selected_date))
            & self.frame.hora_original.eq(int(hour))
        ]
        if len(match) != 1:
            raise ValueError("No existe una única fila RAMA para esa estación, fecha y etiqueta horaria.")
        row = match.iloc[0]
        gases = {column: _finite(row[column]) for column in GAS_COLUMNS}
        observed = _finite(row[TARGETS[target]])
        policy = self.hybrid_policy[target]
        external = next((item for item in self.hybrid_external_metrics
                         if item.get("target") == target
                         and item.get("scope") == "RAMA 2023 one-time external diagnostic"), {})
        validation = policy.get("validation", {}).get("temporal_seen_station", {})
        output: dict[str, Any] = {
            "source": "RAMA 2023", "target": target, "unit": "µg/m³", "station": station,
            "station_name": str(self.station_rows.loc[station, "station_name"]),
            "fecha": selected_date.isoformat(), "hora_original": int(hour),
            "observed": observed, "observed_unit": "µg/m³",
            "observed_label": "Medición observada RAMA" if observed is not None else "Sin medición observada",
            "inputs": {"source": "RAMA 2023", "unit": "ppm", "values": gases},
            "status": "abstained", "estimate": None, "reason": None,
            "method_version": "híbrido experimental no meteorológico v1",
            "policy": policy["selected_policy"], "attempted_methods": [],
            "model_metrics": {"validation_2022_temporal": validation,
                              "external_2023_once": external},
            "scope": "Estación RAMA admitida; misma fecha y HORA. No es pronóstico ni superficie territorial.",
            "warning": "Resultado experimental por estación. Las métricas agregadas no representan la precisión de esta fila ni una categoría sanitaria oficial.",
        }
        other_column = "PM10_ug_m3" if target == "PM2.5" else "PM25_ug_m3"
        other_value = _finite(row[other_column])
        output["inputs"]["complementary_particle"] = {
            "column": other_column, "value": other_value, "unit": "µg/m³",
            "label": "PM10 observada" if target == "PM2.5" else "PM2.5 observada",
        }
        gas_valid = all(value is not None and value >= 0 for value in gases.values())
        admitted = policy.get("method_admission_station_codes", {})
        for method in policy["candidate_order"]:
            if station not in set(admitted.get(method, [])):
                output["attempted_methods"].append({"method": method, "status": "not_admitted",
                                                    "reason": "La estación no alcanzó 500 casos de validación para este método."})
                continue
            candidate = None
            predictors: list[str] = []
            if method == "idw_pm_direct_p2_k5":
                candidate = self._hybrid_idw(target, station, selected_date, int(hour))
                if candidate is None:
                    output["attempted_methods"].append({"method": method, "status": "no_spatial_support",
                                                        "reason": "Falla el soporte geométrico o faltan al menos tres donantes PM simultáneos."})
                    continue
                predictors = candidate["predictors"]
            else:
                if not gas_valid:
                    output["attempted_methods"].append({"method": method, "status": "invalid_gases",
                                                        "reason": "El modelo de gases requiere O₃, CO, NO₂ y SO₂ simultáneos, numéricos y no negativos."})
                    continue
                if method == "gas4_other_particle" and (other_value is None or other_value < 0):
                    output["attempted_methods"].append({"method": method, "status": "missing_complementary_particle",
                                                        "reason": "Falta la partícula complementaria observada o es negativa."})
                    continue
                bundle = self.hybrid_models[target][method]
                date_parts = selected_date
                context = {
                    "hour_sin": math.sin(2 * math.pi * (int(hour) - 1) / 24),
                    "hour_cos": math.cos(2 * math.pi * (int(hour) - 1) / 24),
                    "month_sin": math.sin(2 * math.pi * (date_parts.month - 1) / 12),
                    "month_cos": math.cos(2 * math.pi * (date_parts.month - 1) / 12),
                    "lat": float(row["lat"]), "lon": float(row["lon"]),
                }
                values = dict(gases)
                if method == "gas4_other_particle":
                    values[other_column] = other_value
                feature_values = {**values, **context}
                feature_vector = np.asarray([[feature_values[name] for name in bundle["features"]]], dtype=float)
                raw_estimate = float(bundle["model"].predict(feature_vector)[0])
                candidate = {"estimate": raw_estimate}
                predictors = list(bundle["features"])
            raw_estimate = float(candidate["estimate"])
            if not math.isfinite(raw_estimate) or raw_estimate < 0:
                output["attempted_methods"].append({"method": method, "status": "negative_or_invalid_output",
                                                    "reason": "La salida negativa o no finita se rechaza sin recortarla."})
                continue
            output.update({
                "status": "estimated", "estimate": raw_estimate, "method": method,
                "used_predictors": predictors, "idw_donors": candidate.get("donors", []),
                "method_version": f"híbrido v1 · {method} · selección 2022",
                "model_version": f"híbrido v1 · {method} · selección 2022",
                "training_period": "2022-01-01 a 2022-10-19 (estaciones de desarrollo; Q4 y 2023 fuera del ajuste)",
                "reason": None,
            })
            output["attempted_methods"].append({"method": method, "status": "selected"})
            return output
        output["reason"] = "Ningún método produjo una estimación admisible con sus entradas y soporte 2022; no se imputaron datos ni se extrapoló fuera del soporte."
        return output

    def map_points(self, pollutant: str, date_text: str, hour: int, municipality_lookup) -> dict[str, Any]:
        """Build station-only map data; particle values use the exact estimate path."""
        pollutant = str(pollutant)
        if pollutant not in POLLUTANTS:
            raise ValueError("Elige uno de los seis contaminantes RAMA disponibles.")
        _, _, selected_date = self._validate_filter("ALL", "day", date_text)
        if isinstance(hour, bool) or int(hour) != hour or not 1 <= int(hour) <= 24:
            raise ValueError("La etiqueta horaria debe ser un valor RAMA entre 1 y 24.")
        column = POLLUTANTS[pollutant]["column"]
        day_rows = self.frame.loc[
            self.frame["fecha"].eq(pd.Timestamp(selected_date))
            & self.frame["hora_original"].eq(int(hour))
        ].set_index("station_code", drop=False)
        metric = None
        if pollutant in TARGETS:
            metric = next((row for row in self.hybrid_external_metrics
                           if row.get("scope") == "RAMA 2023 one-time external diagnostic"
                           and row.get("target") == pollutant), None)
        points = []
        for station in sorted(self.station_codes):
            row = day_rows.loc[station]
            station_info = self.station_rows.loc[station]
            lat, lon = float(station_info["lat"]), float(station_info["lon"])
            observed = _finite(row[column])
            municipalities = municipality_lookup(lat, lon)
            common = {
                "station": station,
                "station_name": str(station_info["station_name"]),
                "lat": lat,
                "lon": lon,
                "municipalities": municipalities,
                "date": selected_date.isoformat(),
                "hora_original": int(hour),
                "pollutant": pollutant,
                "unit": POLLUTANTS[pollutant]["unit"],
                "observed": observed,
                "observed_level": self.concentration_level(pollutant, observed),
                "estimate_level": None,
                "estimate": None,
                "value": observed,
                "source": "RAMA 2023",
                "method": "observed",
                "inputs": None,
                "model_metrics": None,
                "reason": None,
            }
            if pollutant in TARGETS:
                result = self.hybrid_estimate(pollutant, station, selected_date.isoformat(), int(hour))
                common.update({
                    "status": result["status"],
                    "observed": result["observed"],
                    "estimate": result["estimate"],
                    "estimate_level": self.concentration_level(pollutant, result["estimate"]),
                    "value": result["estimate"],
                    "method": "hybrid_no_weather_v1",
                    "method_used": result.get("method"),
                    "inputs": result["inputs"]["values"],
                    "complementary_particle": result["inputs"].get("complementary_particle"),
                    "used_predictors": result.get("used_predictors", []),
                    "idw_donors": result.get("idw_donors", []),
                    "attempted_methods": result.get("attempted_methods", []),
                    "reason": result["reason"],
                    "model_version": result.get("model_version"),
                    "warning": result.get("warning"),
                    "model_metrics": metric,
                    "validation_metrics": result.get("model_metrics", {}).get("validation_2022_temporal"),
                })
                if result["status"] == "abstained":
                    common["value"] = None
            elif observed is None:
                common["status"] = "missing"
            elif observed < 0:
                common["status"] = "quality_flag"
                common["reason"] = "Valor negativo conservado de la fuente; requiere revisión de calidad."
            else:
                common["status"] = "observed"
            points.append(common)
        counts = {state: sum(point["status"] == state for point in points)
                  for state in ("observed", "estimated", "missing", "abstained", "quality_flag")}
        return {
            "source": "RAMA 2023",
            "date": selected_date.isoformat(),
            "hora_original": int(hour),
            "pollutant": pollutant,
            "unit": POLLUTANTS[pollutant]["unit"],
            "station_count": len(points),
            "counts": counts,
            "points": points,
            "spatial_scope": "Estaciones RAMA con ubicación respaldada; sin agregación municipal ni interpolación de superficie.",
        }

    def evaluation(self) -> dict[str, Any]:
        return {**self._evaluation, "hybrid": {
            "version": "híbrido experimental no meteorológico v1",
            "selection": list(self.hybrid_policy.values()),
            "validation_2022": self.hybrid_validation_metrics,
            "external_2023_once": self.hybrid_external_metrics,
            "missing_2023_availability": self.hybrid_missing_coverage,
            "rolling_temporal_2022": self.hybrid_rolling_metrics,
            "forward_temporal_2022": self.hybrid_forward_metrics,
            "rule": "selección temporal 2022; estaciones admitidas por soporte >=500 casos de validación; no hay estimación municipal ni sanitaria",
            "external_2023_used_for_selection": False,
            "external_2023_blind_independence": False,
            "external_2023_note": "Se revisaron métricas preliminares de candidatos en RAMA 2023 antes de cerrar la política; el diagnóstico final de 2023 no es ciego ni una aceptación externa independiente.",
        }}

    def plot_path(self, name: str) -> Path:
        allowed = {filename for pair in PLOT_FILES.values() for filename in pair}
        if name not in allowed:
            raise ValueError("Gráfica no encontrada.")
        path = PLOTS_DIR / name
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
