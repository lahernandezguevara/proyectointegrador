"""Datos locales y puente mínimo al estimador congelado del ensayo multisitio."""

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ESSAY = ROOT / "AirGeoMX_Multisitio_Local_Ejecucion_v1"
PROTOCOL = ESSAY / "protocolo"
sys.path.insert(0, str(ESSAY))

from modelos import estimar  # noqa: E402 - reutiliza el código original sin copiarlo
from protocolo import reproducir_geometria as geo  # noqa: E402


def _ring_state(lon, lat, ring):
    """-1 exterior, 0 frontera, 1 interior; ray casting con frontera explícita."""
    inside = False
    x0, y0 = ring[-1]
    for x1, y1 in ring:
        cross = (lon - x0) * (y1 - y0) - (lat - y0) * (x1 - x0)
        if abs(cross) <= 1e-13 and min(x0, x1) <= lon <= max(x0, x1) and min(y0, y1) <= lat <= max(y0, y1):
            return 0
        if (y0 > lat) != (y1 > lat):
            at_x = x0 + (lat - y0) * (x1 - x0) / (y1 - y0)
            if at_x > lon:
                inside = not inside
        x0, y0 = x1, y1
    return 1 if inside else -1


def _polygon_covers(lon, lat, rings):
    outer = _ring_state(lon, lat, rings[0])
    if outer == -1:
        return False
    if outer == 0:
        return True
    for hole in rings[1:]:
        state = _ring_state(lon, lat, hole)
        if state == 0:
            return True
        if state == 1:
            return False
    return True


class LocalData:
    def __init__(self):
        self.rules = json.loads((PROTOCOL / "reglas_comparacion_v1.json").read_text(encoding="utf-8"))
        config = json.loads((PROTOCOL / "insumos/configuracion.json").read_text(encoding="utf-8"))
        self.coords = config["coordenadas"]
        self.xy = geo.project(self.coords, self.rules["proyeccion"])
        self.records = {}
        for code in self.rules["estaciones"]:
            rows = json.loads((PROTOCOL / "insumos" / f"{code}_registros.json").read_text(encoding="utf-8"))
            self.records[code] = {(r["fecha"], r["hora"]): r for r in rows}
            if len(self.records[code]) != 168:
                raise ValueError(f"Rejilla incompleta: {code}")
        self.features = json.loads((ROOT / "ZMVM_84_INEGI_2025.geojson").read_text(encoding="utf-8"))["features"]
        if len(self.features) != 84:
            raise ValueError("El paquete territorial no contiene 84 demarcaciones")
        self.municipalities = []
        for feature in self.features:
            geom = feature["geometry"]
            polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            all_points = [p for polygon in polygons for ring in polygon for p in ring]
            self.municipalities.append({
                "id": feature["properties"]["cvegeo"],
                "name": feature["properties"]["nomgeo"],
                "polygons": polygons,
                "bbox": (min(p[0] for p in all_points), min(p[1] for p in all_points),
                         max(p[0] for p in all_points), max(p[1] for p in all_points)),
            })
        with (ESSAY / "resultados/metricas_objetivo.csv").open(encoding="utf-8-sig", newline="") as f:
            self.metrics = list(csv.DictReader(f))
        with (ESSAY / "resultados/cobertura_objetivo.csv").open(encoding="utf-8-sig", newline="") as f:
            self.coverage = list(csv.DictReader(f))

    def municipality(self, lat, lon):
        matches = []
        for m in self.municipalities:
            west, south, east, north = m["bbox"]
            if west <= lon <= east and south <= lat <= north and any(
                _polygon_covers(lon, lat, polygon) for polygon in m["polygons"]
            ):
                matches.append(m)
        # Una frontera compartida pertenece geométricamente a ambas demarcaciones.
        return [{"id": m["id"], "name": m["name"]} for m in sorted(matches, key=lambda m: m["id"])]

    def map_data(self):
        return {
            "municipalities": [{"id": m["id"], "name": m["name"], "polygons": m["polygons"],
                                "bbox": m["bbox"]} for m in self.municipalities],
            "stations": [{"code": c, "name": self.coords[c]["nombre"],
                          "lat": self.coords[c]["latitud"], "lon": self.coords[c]["longitud"]}
                         for c in self.rules["estaciones"]],
        }

    def values_at(self, day, hour):
        if not self.rules["periodo"][0] <= day <= self.rules["periodo"][1] or hour not in self.rules["horas"]:
            raise ValueError("Fecha u hora fuera del periodo fijado")
        return {c: self.records[c][(day, hour)]["valor"] for c in self.rules["estaciones"]}

    def estimate(self, day, hour, mode, lat=None, lon=None, target=None):
        values = self.values_at(day, hour)
        if mode == "consulta":
            if lat is None or lon is None or not all(math.isfinite(v) for v in (lat, lon)):
                raise ValueError("Latitud y longitud finitas son obligatorias")
            matches = self.municipality(lat, lon)
            point = {"lat": lat, "lon": lon, "municipalities": matches}
            if not matches:
                return {"mode": mode, "point": point, "territory": "fuera_de_ZMVM",
                        "measurements": values, "result": None, "reference": None}
            code = "__PUNTO__"
            projection = self.rules["proyeccion"]
            xy = dict(self.xy)
            xy[code] = (projection["radio_m"] * math.cos(math.radians(projection["origen_lat"]))
                        * math.radians(lon - projection["origen_lon"]),
                        projection["radio_m"] * math.radians(lat - projection["origen_lat"]))
            donors = values
            reference = None
        elif mode == "evaluacion":
            if target not in self.rules["objetivos"]:
                raise ValueError("Objetivo retenido inválido")
            code = target
            lat, lon = self.coords[code]["latitud"], self.coords[code]["longitud"]
            point = {"lat": lat, "lon": lon, "municipalities": self.municipality(lat, lon)}
            xy = self.xy
            donors = {c: v for c, v in values.items() if c != target}
            assert target not in donors
            reference = values[target]
        else:
            raise ValueError("Modo inválido")
        result = estimar(code, donors, xy, self.rules)
        assert all(c != code for _, c in result["ranking"])
        selected = [{"code": c, "distance_m": d, "value_ppm": donors[c],
                     "weight_idw": result["pesos_IDW"][c] if result["emitir"] else None,
                     "weight_nn": result["pesos_NN"][c] if result["emitir"] else None}
                    for d, c in result["elegidos"]]
        public_result = {
            "state": result["clase"], "emit": result["emitir"], "margin_m": result["margen_m"],
            "area_m2": result["area_m2"], "available_ranked": [c for _, c in result["ranking"]],
            "selected": selected, "hull": result["poligono"], "neighbor": result["vecino"],
            "nn_ppm": result["estimacion_NN"], "idw_ppm": result["estimacion_IDW"],
        }
        return {"mode": mode, "point": point, "territory": "ZMVM", "target": target if mode == "evaluacion" else None,
                "measurements": values, "result": public_result, "reference": reference,
                "errors": {"NN": result["estimacion_NN"] - reference if result["emitir"] and reference is not None else None,
                           "IDW": result["estimacion_IDW"] - reference if result["emitir"] and reference is not None else None}}

    def metrics_data(self):
        return {"metrics": self.metrics, "coverage": self.coverage,
                "summary": json.loads((ESSAY / "resultados/resumen_metricas.json").read_text(encoding="utf-8"))}
