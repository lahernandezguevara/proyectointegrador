"""Consulta horaria de la red anual fijada y del estimador comprobado."""
import csv
import calendar
from contextlib import closing
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / 'AirGeoMX_Multisitio_Local_Ejecucion_v1'
sys.path.insert(0, str(OLD))
from modelos import estimar  # noqa: E402
from protocolo import reproducir_geometria as geo  # noqa: E402

# Geometría territorial idéntica a la aplicación local anterior.
from importlib.util import spec_from_file_location, module_from_spec
_spec = spec_from_file_location('territorio_zmvm', ROOT / 'app_zmvm/data.py')
_territorio = module_from_spec(_spec)
_spec.loader.exec_module(_territorio)
_polygon_covers = _territorio._polygon_covers


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


class AnnualData:
    def __init__(self):
        self.config = json.loads((ROOT / 'evaluacion_anual_o3_2023_v1/configuracion_fijada.json').read_text(encoding='utf-8'))
        for entry in self.config['codigo'].values():
            path = ROOT / entry['ruta']
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('Cambió el código fijado: ' + entry['ruta'])
        self.rules = json.loads((OLD / 'protocolo/reglas_comparacion_v1.json').read_text(encoding='utf-8'))
        if hashlib.sha256((OLD / 'protocolo/reglas_comparacion_v1.json').read_bytes()).hexdigest() != self.config['reglas_sha256']:
            raise ValueError('Cambió la regla fijada')
        network = json.loads((ROOT / 'diagnostico_red_anual_2023/configuracion_red.json').read_text(encoding='utf-8'))
        self.stations = self.config['estaciones']
        if [s['uid'] for s in self.stations] != network['principal'] or len(self.stations) != 32:
            raise ValueError('Red anual principal alterada')
        self.by_code = {s['codigo']: s for s in self.stations}
        self.by_uid = {s['uid']: s for s in self.stations}
        decisions = {r['estacion_uid']: r for r in read_csv(ROOT / 'diagnostico_red_anual_2023/decisiones_estaciones.csv')}
        if any(decisions[s['uid']]['decision'] != 'principal' or
               any(s[field] != decisions[s['uid']][column] for field, column in
                   (('codigo', 'codigo'), ('red', 'red'), ('fuente', 'fuente_anual'),
                    ('latitud_ficha', 'latitud_ficha'), ('longitud_ficha', 'longitud_ficha')))
               for s in self.stations):
            raise ValueError('Identidad o coordenadas de la red principal alteradas')
        self.coords = {s['codigo']: {'latitud': float(s['latitud_ficha']), 'longitud': float(s['longitud_ficha'])} for s in self.stations}
        self.xy = geo.project(self.coords, self.rules['proyeccion'])
        features = json.loads((ROOT / 'ZMVM_84_INEGI_2025.geojson').read_text(encoding='utf-8'))['features']
        if len(features) != 84:
            raise ValueError('Demarcaciones incompletas')
        self.municipalities = []
        for feature in features:
            geom = feature['geometry']
            polygons = geom['coordinates'] if geom['type'] == 'MultiPolygon' else [geom['coordinates']]
            points = [p for poly in polygons for ring in poly for p in ring]
            self.municipalities.append({'id': feature['properties']['cvegeo'], 'name': feature['properties']['nomgeo'],
                'polygons': polygons, 'bbox': (min(p[0] for p in points), min(p[1] for p in points),
                                              max(p[0] for p in points), max(p[1] for p in points))})
        self.station_map = []
        for s in self.stations:
            c = self.coords[s['codigo']]
            self.station_map.append({'uid': s['uid'], 'code': s['codigo'], 'name': decisions[s['uid']]['nombre'],
                'network': s['red'], 'source': s['fuente'], 'lat': c['latitud'], 'lon': c['longitud'],
                'external': not bool(self.municipality(c['latitud'], c['longitud']))})
        index = HERE / 'mediciones_2023.sqlite'
        if not index.exists():
            raise FileNotFoundError('Falta el índice local. Ejecute preparar_indice.py una vez.')
        with closing(sqlite3.connect(f'file:{index.as_posix()}?mode=ro', uri=True)) as db:
            signature = db.execute("SELECT valor FROM metadata WHERE clave='configuracion_sha256'").fetchone()
            base_hash = db.execute("SELECT valor FROM metadata WHERE clave='base_sha256'").fetchone()
            count = db.execute('SELECT COUNT(*) FROM mediciones').fetchone()[0]
        if signature != (self.config['firma_sha256'],) or base_hash != (self.config['sha256_insumos']['base'],) or count != 32 * 8760:
            raise ValueError('Índice local incompatible o incompleto')
        results = ROOT / 'evaluacion_anual_o3_2023_v1/resultados'
        self.metrics = {p: read_csv(results / f'metricas_{p}.csv') for p in ('mensual', 'anual', 'periodos')}
        self.coverage = {p: read_csv(results / f'cobertura_{p}.csv') for p in ('mensual', 'anual', 'periodos')}
        self.summary = json.loads((results / 'resumen.json').read_text(encoding='utf-8'))
        self.support = self._load_support(network)

    def _load_support(self, network):
        """Valida la tabla conservada y suma el año sin recalcular geometría."""
        grid_path = ROOT / 'AirGeoMX_Viabilidad_Anual_2023_v1/resultados/malla_2km.csv'
        if hashlib.sha256(grid_path.read_bytes()).hexdigest() != network['malla_sha256']:
            raise ValueError('Cambió la malla del diagnóstico anual')
        if (network['reglas_sha256'] != self.config['reglas_sha256'] or
                network['k'] != self.config['k'] or network['radio_maximo_m'] is not None):
            raise ValueError('Geometría incompatible con el diagnóstico anual')
        grid = read_csv(grid_path)
        if len(grid) != 2321 or len({p['id_punto'] for p in grid}) != 2321:
            raise ValueError('Malla anual incompleta')
        by_id = {p['id_punto']: p for p in grid}
        rows = read_csv(ROOT / 'diagnostico_red_anual_2023/soporte_punto_mes.csv')
        months = {f'2023-{month:02d}': {} for month in range(1, 13)}
        for row in rows:
            month, point_id = row['mes'], row['id_punto']
            if month not in months or point_id not in by_id or point_id in months[month]:
                raise ValueError('Filas de soporte duplicadas o desconocidas')
            point = by_id[point_id]
            if any(row[key] != point[key] for key in ('cvegeo', 'municipio', 'longitud', 'latitud')):
                raise ValueError('La geometría del soporte difiere de la malla')
            hours = calendar.monthrange(2023, int(month[-2:]))[1] * 24
            support = int(row['principal_soporte_horas'])
            states = [int(row[f'principal_{key}']) for key in ('falta_5', 'borde', 'degenerada', 'exterior')]
            if int(row['horas']) != hours or support + sum(states) != hours or not 0 <= support <= hours:
                raise ValueError('Denominador o estados de soporte incompatibles')
            if not math.isclose(float(row['principal_soporte_pct']), 100 * support / hours, abs_tol=1e-9):
                raise ValueError('Porcentaje mensual de soporte incompatible')
            months[month][point_id] = support
        if len(rows) != 2321 * 12 or any(len(points) != 2321 for points in months.values()):
            raise ValueError('Faltan puntos o meses en el soporte anual')
        total = sum(sum(points.values()) for points in months.values())
        diagnostic = json.loads((ROOT / 'diagnostico_red_anual_2023/resumen.json').read_text(encoding='utf-8'))
        if total != diagnostic['principal']['soporte'] or diagnostic['principal']['estaciones'] != 32:
            raise ValueError('El total de soporte difiere del diagnóstico conservado')
        annual = {point_id: sum(month[point_id] for month in months.values()) for point_id in by_id}
        return {'grid': grid, 'months': months, 'annual': annual}

    def support_data(self, period):
        if period == '2023':
            counts, hours = self.support['annual'], 8760
        elif period in self.support['months']:
            counts = self.support['months'][period]
            hours = calendar.monthrange(2023, int(period[-2:]))[1] * 24
        else:
            raise ValueError('Periodo de soporte inválido')
        return {'period': period, 'hours': hours, 'network': 'principal', 'stations': 32,
                'grid_points': 2321, 'points': [
                    {'id': row['id_punto'], 'municipality': row['municipio'], 'cvegeo': row['cvegeo'],
                     'lat': float(row['latitud']), 'lon': float(row['longitud']),
                     'support_hours': counts[row['id_punto']], 'support_pct': 100 * counts[row['id_punto']] / hours}
                    for row in self.support['grid']]}

    def municipality(self, lat, lon):
        matches = []
        for m in self.municipalities:
            west, south, east, north = m['bbox']
            if west <= lon <= east and south <= lat <= north and any(_polygon_covers(lon, lat, poly) for poly in m['polygons']):
                matches.append({'id': m['id'], 'name': m['name']})
        return sorted(matches, key=lambda m: m['id'])

    def map_data(self):
        return {'municipalities': self.municipalities, 'stations': self.station_map}

    def values_at(self, day, hour):
        try:
            d = date.fromisoformat(day)
        except (TypeError, ValueError):
            raise ValueError('Fecha inválida')
        if d.year != 2023 or type(hour) is not int or not 0 <= hour < 24:
            raise ValueError('Seleccione una etiqueta publicada de 2023')
        with closing(sqlite3.connect(f'file:{(HERE / "mediciones_2023.sqlite").as_posix()}?mode=ro', uri=True)) as db:
            rows = db.execute('SELECT uid, valor FROM mediciones WHERE fecha=? AND hora=?', (day, hour)).fetchall()
        if len(rows) != 32:
            raise ValueError('Etiqueta incompleta en el índice')
        values = {self.by_uid[uid]['codigo']: value for uid, value in rows}
        return {s['codigo']: values[s['codigo']] for s in self.stations}

    def estimate(self, day, hour, mode, lat=None, lon=None, target=None):
        values = self.values_at(day, hour)
        available = sum(v is not None for v in values.values())
        if mode == 'consulta':
            if lat is None or lon is None or not all(math.isfinite(v) for v in (lat, lon)) or abs(lat) > 90 or abs(lon) > 180:
                raise ValueError('Coordenadas válidas obligatorias')
            point = {'lat': lat, 'lon': lon, 'municipalities': self.municipality(lat, lon)}
            if not point['municipalities']:
                return {'mode': mode, 'point': point, 'territory': 'fuera_de_ZMVM', 'available_count': available,
                    'measurements': values, 'result': None, 'reference': None, 'errors': None}
            code = '__PUNTO__'
            projection = self.rules['proyeccion']
            xy = dict(self.xy)
            xy[code] = (projection['radio_m'] * math.cos(math.radians(projection['origen_lat'])) *
                math.radians(lon - projection['origen_lon']), projection['radio_m'] * math.radians(lat - projection['origen_lat']))
            donors = values
            reference = None
        elif mode == 'evaluacion':
            if target not in self.by_code:
                raise ValueError('Estación objetivo inválida')
            code = target
            c = self.coords[code]
            point = {'lat': c['latitud'], 'lon': c['longitud'], 'municipalities': self.municipality(c['latitud'], c['longitud'])}
            xy = self.xy
            donors = {c: v for c, v in values.items() if c != target}
            reference = values[target]  # nunca se pasa al estimador
        else:
            raise ValueError('Modo inválido')
        result = estimar(code, donors, xy, self.rules)
        selected = [{'uid': self.by_code[c]['uid'], 'code': c, 'distance_m': d, 'value_ppm': donors[c],
            'weight_idw': result['pesos_IDW'][c] if result['emitir'] else None,
            'weight_nn': result['pesos_NN'][c] if result['emitir'] else None} for d, c in result['elegidos']]
        public = {'state': result['clase'], 'emit': result['emitir'], 'margin_m': result['margen_m'], 'area_m2': result['area_m2'],
            'available_ranked': [c for _, c in result['ranking']], 'selected': selected,
            'hull': result['poligono'], 'neighbor': result['vecino'],
            'nn_ppm': result['estimacion_NN'], 'idw_ppm': result['estimacion_IDW']}
        return {'mode': mode, 'point': point, 'territory': 'ZMVM' if point['municipalities'] else 'externa_objetivo',
            'target': target if mode == 'evaluacion' else None, 'available_count': available,
            'measurements': values, 'result': public, 'reference': reference,
            'errors': {'NN': public['nn_ppm'] - reference if public['emit'] and reference is not None else None,
                       'IDW': public['idw_ppm'] - reference if public['emit'] and reference is not None else None}}

    def metrics_data(self):
        return {'metrics': self.metrics, 'coverage': self.coverage, 'summary': self.summary,
                'stations': [{'uid': s['uid'], 'code': s['codigo']} for s in self.stations]}


SAMPLE_ROOT = ROOT / 'evidencia_segundo_avance_2026-11-29' / 'originales'
SAMPLE_LABELS = {
    'CO': 'Monóxido de carbono',
    'NO2': 'Dióxido de nitrógeno',
}


def sample_hour_label(hour):
    """Conserva el intervalo horario tal como lo publica la tabla SINAICA."""
    hour = int(hour)
    if not 0 <= hour <= 23:
        raise ValueError('Hora SINAICA inválida')
    start = 23 if hour == 0 else hour - 1
    end = hour
    return f'{start}:00 - {end}:00'


class SampleData:
    """Muestras oficiales pequeñas; separadas de la base anual de O3."""
    def __init__(self, annual):
        self.annual = annual
        metadata_path = ROOT / 'fuentes_conservadas' / 'metadatos_sinaica.json'
        self.sinaica = {int(s['id']): s for s in json.loads(metadata_path.read_text(encoding='utf-8'))}
        self.samples = {}
        self._evaluation_cache = {}
        self._support_cache = {}
        for pollutant in SAMPLE_LABELS:
            self.samples[pollutant] = self._load_pollutant(pollutant)

    def _load_pollutant(self, pollutant):
        folder = SAMPLE_ROOT / pollutant
        files = sorted(folder.glob(f'SINAICA_validado_*_{pollutant}_2023-07-01_07.json'))
        if not files:
            return {'code': pollutant, 'name': SAMPLE_LABELS[pollutant], 'unit': None, 'stations': {}}
        stations = {}
        common_units = set()
        for path in files:
            doc = json.loads(path.read_text(encoding='utf-8'))
            request = doc.get('request', {})
            if (request.get('pollutant') != pollutant or request.get('data_type') != 'V' or
                    request.get('base') != 1 or request.get('start_date') != '2023-07-01' or
                    request.get('end_date') != '2023-07-07' or doc.get('source_url') != 'https://sinaica.inecc.gob.mx/data.php?tipo=V'):
                raise ValueError(f'Metadatos de procedencia incompatibles: {path.name}')
            station_meta = self.sinaica.get(int(request['station_id']))
            if not station_meta or station_meta.get('nombre') != request.get('station_name'):
                raise ValueError(f'Identidad SINAICA no comprobada: {path.name}')
            code = station_meta['codigo']
            if code not in self.annual.coords or code in stations:
                raise ValueError(f'Estación duplicada o ajena a la red fijada: {code}')
            official_coords = (float(station_meta['lat']), float(station_meta['long']))
            fixed_coords = (self.annual.coords[code]['latitud'], self.annual.coords[code]['longitud'])
            if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-10) for a, b in zip(official_coords, fixed_coords)):
                raise ValueError(f'Coordenadas SINAICA distintas a la ficha fijada: {code}')

            raw = doc.get('raw_response', [])
            table = doc.get('table', {})
            if len(raw) != 168 or table.get('headers') != ['Parámetro', 'Fecha', 'Hora', 'Concentraciones horarias', 'Unidad']:
                raise ValueError(f'Muestra semanal incompleta o tabla alterada: {path.name}')
            values, table_values = {}, {}
            for rec in raw:
                day = date.fromisoformat(rec['fecha']).isoformat()
                hour = int(rec['hora'])
                key = (day, hour)
                expected_id = f"{request['station_id']}{pollutant}{day[2:4]}{day[5:7]}{day[8:10]}{hour:02d}"
                if key in values or rec.get('id') != expected_id or rec.get('val') != 1:
                    raise ValueError(f'Clave repetida o registro validado incompatible: {path.name}')
                value = rec.get('valor')
                if value is not None:
                    value = float(value)
                    if not math.isfinite(value):
                        raise ValueError(f'Valor no finito: {path.name}')
                values[key] = {'value': value, 'label': sample_hour_label(hour), 'raw_value': None}
            if len(values) != 168:
                raise ValueError(f'Faltan etiquetas horarias: {path.name}')
            for row in table.get('rows', []):
                if len(row) != 5 or row[0] != pollutant:
                    raise ValueError(f'Fila de tabla incompatible: {path.name}')
                day = date.fromisoformat(row[1]).isoformat()
                matches = [key for key, item in values.items() if key[0] == day and item['label'] == row[2]]
                if len(matches) != 1 or matches[0] in table_values:
                    raise ValueError(f'Etiqueta horaria duplicada o no original: {path.name}')
                value = float(row[3])
                if not math.isfinite(value) or row[4] == '':
                    raise ValueError(f'Valor o unidad ausente en tabla: {path.name}')
                table_values[matches[0]] = (value, row[3], row[4])
            if set(table_values) != {key for key, v in values.items() if v['value'] is not None}:
                raise ValueError(f'Faltantes distintos entre respuesta y tabla: {path.name}')
            unit_set = {v[2] for v in table_values.values()}
            if len(unit_set) != 1:
                raise ValueError(f'Unidades mezcladas en una misma estación: {path.name}')
            unit = next(iter(unit_set))
            common_units.add(unit)
            for key, (value, raw_value, _) in table_values.items():
                if not math.isclose(values[key]['value'], value, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f'La tabla no coincide con el valor crudo: {path.name}')
                values[key]['raw_value'] = raw_value
            stations[code] = {
                'code': code, 'name': station_meta['nombre'], 'station_id': int(request['station_id']),
                'lat': official_coords[0], 'lon': official_coords[1], 'unit': unit,
                'values': values, 'raw_path': str(path.relative_to(ROOT)),
            }
        if len(common_units) != 1:
            raise ValueError(f'Unidades distintas entre estaciones para {pollutant}: {sorted(common_units)}')
        return {'code': pollutant, 'name': SAMPLE_LABELS[pollutant], 'unit': next(iter(common_units)), 'stations': stations}

    def metadata(self):
        pollutants = [{'code': 'O3', 'name': 'Ozono', 'unit': 'ppm', 'kind': 'annual',
                       'start_date': '2023-01-01', 'end_date': '2023-12-31',
                       'station_count': 32, 'stations': [{'code': s['codigo'], 'name': s['codigo']} for s in self.annual.stations],
                       'sample_note': 'Serie anual original de O3.'}]
        for code, data in self.samples.items():
            days = sorted({day for station in data['stations'].values() for day, _ in station['values']})
            nstations = len(data['stations'])
            pollutants.append({
                'code': code, 'name': data['name'], 'unit': data['unit'], 'kind': 'sample',
                'start_date': days[0] if days else None, 'end_date': days[-1] if days else None,
                'dates': days, 'station_count': nstations,
                'stations': [{'code': s['code'], 'name': s['name'], 'lat': s['lat'], 'lon': s['lon'],
                              'observations': sum(v['value'] is not None for v in s['values'].values()),
                              'missing': sum(v['value'] is None for v in s['values'].values()),
                              'zeros': sum(v['value'] == 0 for v in s['values'].values())}
                             for s in sorted(data['stations'].values(), key=lambda s: s['code'])],
                'hours': [{'hour': h, 'label': sample_hour_label(h)} for h in range(24)],
                'sample_note': 'Muestra exploratoria SINAICA validada, del 1 al 7 de julio de 2023; no es una base anual.',
                'unit_note': ('Las tablas validadas (tipo=V, base=1) registran ppm en CAM244, IZT252, MER256 y UIZ268, del 1 a  l 7/07/2023 (657 filas); alcance limitado a estas consultas. '
                              'Se mantiene la unidad de la tabla original sin conversión.' if code == 'NO2' else None),
                'point_estimation': nstations >= 5,
                'heldout_evaluation': nstations >= 6,
            })
        return {'pollutants': pollutants}

    def get_series(self, pollutant, station, day):
        if pollutant == 'O3':
            if station not in self.annual.by_code:
                raise ValueError('Estación O3 inválida')
            try:
                d = date.fromisoformat(day)
            except (TypeError, ValueError):
                raise ValueError('Fecha inválida')
            if d.year != 2023:
                raise ValueError('La base O3 sólo incluye 2023')
            with closing(sqlite3.connect(f'file:{(HERE / "mediciones_2023.sqlite").as_posix()}?mode=ro', uri=True)) as db:
                rows = db.execute('SELECT hora, valor FROM mediciones WHERE uid=? AND fecha=? ORDER BY hora',
                                  (self.annual.by_code[station]['uid'], day)).fetchall()
            if len(rows) != 24:
                raise ValueError('Serie horaria O3 incompleta')
            return {'pollutant': 'O3', 'station': station, 'date': day, 'unit': 'ppm',
                    'points': [{'hour': int(hour), 'label': f'{int(hour):02d}:00', 'value': value,
                                'raw_value': None if value is None else str(value)} for hour, value in rows],
                    'observed_count': sum(value is not None for _, value in rows), 'expected_count': 24}
        data = self.samples.get(pollutant)
        if not data or station not in data['stations']:
            raise ValueError('La estación no tiene muestra local para este contaminante')
        try:
            date.fromisoformat(day)
        except (TypeError, ValueError):
            raise ValueError('Fecha inválida')
        source = data['stations'][station]
        points = []
        for hour in range(24):
            rec = source['values'].get((day, hour))
            if rec is None:
                raise ValueError('Fecha fuera de la muestra conservada')
            points.append({'hour': hour, 'label': rec['label'], 'value': rec['value'], 'raw_value': rec['raw_value']})
        return {'pollutant': pollutant, 'station': station, 'date': day, 'unit': data['unit'],
                'points': points, 'observed_count': sum(p['value'] is not None for p in points), 'expected_count': 24}

    def _values_at(self, pollutant, day, hour):
        return {code: station['values'].get((day, hour), {}).get('value')
                for code, station in self.samples[pollutant]['stations'].items()}

    def estimate(self, pollutant, day, hour, mode, lat=None, lon=None, target=None):
        data = self.samples.get(pollutant)
        if not data or data['unit'] is None:
            raise ValueError('Este contaminante no tiene datos nuevos disponibles')
        try:
            d = date.fromisoformat(day)
        except (TypeError, ValueError):
            raise ValueError('Fecha inválida')
        if d.isoformat() != day or not 0 <= hour <= 23 or not any(day == k[0] and hour == k[1] for s in data['stations'].values() for k in s['values']):
            raise ValueError('Fecha u hora fuera de la muestra conservada')
        values = self._values_at(pollutant, day, hour)
        available = sum(v is not None for v in values.values())
        if mode == 'consulta':
            if lat is None or lon is None or not all(math.isfinite(v) for v in (lat, lon)) or abs(lat) > 90 or abs(lon) > 180:
                raise ValueError('Coordenadas válidas obligatorias')
            point = {'lat': lat, 'lon': lon, 'municipalities': self.annual.municipality(lat, lon)}
            if not point['municipalities']:
                return {'mode': mode, 'pollutant': pollutant, 'unit': data['unit'], 'point': point,
                        'territory': 'fuera_de_ZMVM', 'available_count': available, 'network_stations': len(data['stations']),
                        'measurements': values, 'result': None, 'reference': None, 'errors': None}
            code = '__PUNTO__'
            projection = self.annual.rules['proyeccion']
            xy = dict(self.annual.xy)
            xy[code] = (projection['radio_m'] * math.cos(math.radians(projection['origen_lat'])) *
                math.radians(lon - projection['origen_lon']), projection['radio_m'] * math.radians(lat - projection['origen_lat']))
            donors, reference = values, None
        elif mode == 'evaluacion':
            if target not in data['stations']:
                raise ValueError('Estación objetivo sin observaciones en esta muestra')
            c = data['stations'][target]
            point = {'lat': c['lat'], 'lon': c['lon'], 'municipalities': self.annual.municipality(c['lat'], c['lon'])}
            code = target
            xy = self.annual.xy
            donors = {c: v for c, v in values.items() if c != target}
            reference = values[target]
        else:
            raise ValueError('Modo inválido')
        result = estimar(code, donors, xy, self.annual.rules)
        selected = [{'uid': self.annual.by_code[c]['uid'], 'code': c, 'distance_m': dist, 'value': donors[c],
                     'weight_idw': result['pesos_IDW'][c] if result['emitir'] else None,
                     'weight_nn': result['pesos_NN'][c] if result['emitir'] else None}
                    for dist, c in result['elegidos']]
        public = {'state': result['clase'], 'emit': result['emitir'], 'margin_m': result['margen_m'],
                  'area_m2': result['area_m2'], 'available_ranked': [c for _, c in result['ranking']],
                  'selected': selected, 'hull': result['poligono'], 'neighbor': result['vecino'],
                  'nn_value': result['estimacion_NN'], 'idw_value': result['estimacion_IDW']}
        return {'mode': mode, 'pollutant': pollutant, 'unit': data['unit'], 'point': point,
                'territory': 'ZMVM' if point['municipalities'] else 'externa_objetivo',
                'target': target if mode == 'evaluacion' else None, 'available_count': available,
                'network_stations': len(data['stations']), 'measurements': values, 'result': public,
                'reference': reference,
                'errors': {'NN': public['nn_value'] - reference if public['emit'] and reference is not None else None,
                           'IDW': public['idw_value'] - reference if public['emit'] and reference is not None else None}}

    @staticmethod
    def _metrics(errors):
        if not errors:
            return {'n': 0, 'MAE': None, 'RMSE': None, 'bias': None}
        return {'n': len(errors), 'MAE': sum(abs(x) for x in errors) / len(errors),
                'RMSE': math.sqrt(sum(x*x for x in errors) / len(errors)), 'bias': sum(errors) / len(errors)}

    def evaluation(self, pollutant):
        if pollutant not in self.samples:
            raise ValueError('La evaluación exploratoria sólo existe para las muestras CO y NO2')
        if pollutant in self._evaluation_cache:
            return self._evaluation_cache[pollutant]
        data = self.samples[pollutant]
        if len(data['stations']) < 6:
            out = {'pollutant': pollutant, 'unit': data['unit'], 'supported': False,
                   'reason': f"Hay {len(data['stations'])} estaciones con datos; al excluir el objetivo quedan {max(0, len(data['stations'])-1)} donantes, menos de k=5.",
                   'candidates': 0, 'abstentions': None, 'n': 0, 'aggregate': [], 'stations': []}
            self._evaluation_cache[pollutant] = out
            return out
        all_errors = {'NN': [], 'IDW p=2': []}
        all_candidates = all_abstentions = 0
        station_rows = []
        times = sorted({key for s in data['stations'].values() for key in s['values']})
        for target in sorted(data['stations']):
            errors = {'NN': [], 'IDW p=2': []}
            candidates = abstentions = 0
            for day, hour in times:
                values = self._values_at(pollutant, day, hour)
                reference = values.get(target)
                if reference is None:
                    continue
                candidates += 1
                donors = {c: v for c, v in values.items() if c != target and v is not None}
                result = estimar(target, donors, self.annual.xy, self.annual.rules)
                if not result['emitir']:
                    abstentions += 1
                    continue
                errors['NN'].append(result['estimacion_NN'] - reference)
                errors['IDW p=2'].append(result['estimacion_IDW'] - reference)
            all_candidates += candidates
            all_abstentions += abstentions
            for model in errors:
                all_errors[model].extend(errors[model])
            station_rows.append({'station': target, 'candidates': candidates, 'abstentions': abstentions,
                                 'NN': self._metrics(errors['NN']), 'IDW p=2': self._metrics(errors['IDW p=2'])})
        out = {'pollutant': pollutant, 'unit': data['unit'], 'supported': True,
               'scope': 'Muestra exploratoria 2023-07-01 a 2023-07-07; no es prueba independiente ni validación anual.',
               'target_excluded_before_donors': True, 'candidates': all_candidates,
               'abstentions': all_abstentions, 'n': len(all_errors['NN']),
               'aggregate': [{'model': model, **self._metrics(values)} for model, values in all_errors.items()],
               'stations': station_rows}
        self._evaluation_cache[pollutant] = out
        return out

    def support_data(self, pollutant, period):
        if pollutant not in self.samples:
            raise ValueError('Contaminante inválido para soporte muestral')
        data = self.samples[pollutant]
        if period != '2023-07-01_2023-07-07':
            raise ValueError('El soporte muestral sólo está disponible del 1 al 7 de julio de 2023')
        if pollutant in self._support_cache:
            return self._support_cache[pollutant]
        grid = self.annual.support['grid']
        times = sorted({key for station in data['stations'].values() for key in station['values']})
        availability = {}
        for day, hour in times:
            donors = self._values_at(pollutant, day, hour)
            pattern = tuple(sorted(code for code, value in donors.items() if value is not None))
            availability[pattern] = availability.get(pattern, 0) + 1
        support_counts = {row['id_punto']: 0 for row in grid}
        patterns = [(codes, count) for codes, count in availability.items() if len(codes) >= self.annual.config['k']]
        for row in grid:
            lon, lat = float(row['longitud']), float(row['latitud'])
            projection = self.annual.rules['proyeccion']
            xy = dict(self.annual.xy)
            xy['__PUNTO__'] = (projection['radio_m'] * math.cos(math.radians(projection['origen_lat'])) *
                math.radians(lon - projection['origen_lon']), projection['radio_m'] * math.radians(lat - projection['origen_lat']))
            supported = 0
            for codes, count in patterns:
                result = estimar('__PUNTO__', {code: 1.0 for code in codes}, xy, self.annual.rules)
                if result['emitir']:
                    supported += count
            support_counts[row['id_punto']] = supported
        hours = len(times)
        out = {'period': period, 'period_label': '1–7 julio 2023 · muestra exploratoria', 'hours': hours,
               'pollutant': pollutant, 'unit': data['unit'], 'network': 'muestra SINAICA',
               'stations': len(data['stations']), 'grid_points': len(grid),
               'points': [{'id': row['id_punto'], 'municipality': row['municipio'], 'cvegeo': row['cvegeo'],
                           'lat': float(row['latitud']), 'lon': float(row['longitud']),
                           'support_hours': support_counts[row['id_punto']],
                           'support_pct': 100 * support_counts[row['id_punto']] / hours if hours else 0}
                          for row in grid]}
        self._support_cache[pollutant] = out
        return out
