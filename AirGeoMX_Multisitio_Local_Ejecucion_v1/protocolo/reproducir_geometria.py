"""AirGeoMX-Multisitio-Local-v1.0: sólo máscaras, distancias y geometría.

Python >=3.9, biblioteca estándar, CPU, sin red ni predicciones.
La selección no recibe concentraciones ni disponibilidad de la referencia.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def hull(points):
    points = sorted(set(points))
    if len(points) < 3:
        return points
    low, high = [], []
    for sequence, chain in [(points, low), (reversed(points), high)]:
        for p in sequence:
            while len(chain) >= 2 and cross(chain[-2], chain[-1], p) <= 0:
                chain.pop()
            chain.append(p)
    return low[:-1]+high[:-1]


def support(target, points, edge_tol, area_tol):
    polygon = hull(points)
    if len(polygon) < 3:
        return 'sin_geometria_suficiente', None, 0.0, polygon
    area = abs(sum(a[0]*b[1]-b[0]*a[1]
                   for a, b in zip(polygon, polygon[1:]+polygon[:1])))/2
    if area <= area_tol:
        return 'sin_geometria_suficiente', None, area, polygon
    margin = min(cross(a, b, target)/math.dist(a, b)
                 for a, b in zip(polygon, polygon[1:]+polygon[:1]))
    state = 'interior' if margin > edge_tol else 'borde' if margin >= -edge_tol else 'exterior'
    return state, margin, area, polygon


def rank_donors(target, available_donors, xy, tie_tol):
    """Empates por grupos anclados al mínimo restante; código ascendente.

    Evita comparadores no transitivos. No se redondean las distancias.
    """
    pairs = sorted((math.dist(xy[target], xy[c]), c)
                   for c in available_donors if c != target)
    ranked = []
    i = 0
    while i < len(pairs):
        j = i+1
        while j < len(pairs) and pairs[j][0]-pairs[i][0] <= tie_tol:
            j += 1
        ranked.extend(sorted(pairs[i:j], key=lambda item: item[1]))
        i = j
    return ranked


def select_case(target, available_donors, xy, k, rules):
    ranked = rank_donors(target, available_donors, xy, rules['tolerancia_empate_m'])
    selected = ranked[:k]
    if len(selected) < k:
        state, margin, area, polygon = 'donantes_disponibles_menor_k', None, None, []
    else:
        state, margin, area, polygon = support(xy[target], [xy[c] for d, c in selected],
            rules['tolerancia_borde_m'], rules['tolerancia_area_m2'])
    return ranked, selected, state, margin, area, polygon


def project(coords, projection):
    r = projection['radio_m']
    phi0 = math.radians(projection['origen_lat'])
    return {c: (r*math.cos(phi0)*math.radians(v['longitud']-projection['origen_lon']),
                r*math.radians(v['latitud']-projection['origen_lat']))
            for c, v in coords.items()}


def write_csv(path, rows, fields=None):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_masks(base, rules):
    """Lee valores sólo para construir máscaras; devuelve únicamente booleanos."""
    coords = json.loads((base/'insumos/configuracion.json').read_text())['coordenadas']
    keys = [(f'2023-07-{day:02}', h) for day in range(1, 8) for h in rules['horas']]
    masks = {}
    for c in rules['estaciones']:
        records = json.loads((base/'insumos'/f'{c}_registros.json').read_text())
        got = [(r['fecha'], r['hora']) for r in records]
        if len(got) != len(set(got)) or len(got) != 168 or set(got) != set(keys):
            raise ValueError('Rejilla o duplicados: '+c)
        if any(not r['id'].startswith(str(coords[c]['id_sinaica'])+'O3') for r in records):
            raise ValueError('Identidad: '+c)
        if any(r['valor'] is not None and not numeric(r['valor']) for r in records):
            raise ValueError('Valor no nulo inesperado: '+c)
        masks[c] = {(r['fecha'], r['hora']): numeric(r['valor']) for r in records}
    return masks, keys, coords


def verify_prior(base, rules, masks, xy):
    """Contraste etiqueta por etiqueta con la viabilidad global conservada."""
    rows = list(csv.DictReader((base/'insumos/viabilidad_previa/viabilidad_horaria_1008.csv').open(encoding='utf-8-sig')))
    assert len(rows) == 1008
    seen = set()
    for r in rows:
        target = r['objetivo']; key = (r['fecha'], int(r['hora']))
        assert (target, key) not in seen
        seen.add((target, key))
        donors = [c for c in rules['estaciones'] if c != target and masks[c][key]]
        state, _, _, _ = support(xy[target], [xy[c] for c in donors],
            rules['tolerancia_borde_m'], rules['tolerancia_area_m2'])
        assert state == r['clase_geometrica'], (target, key, state)
        assert set(donors) == set(r['donantes_disponibles'].split(';'))
        assert int(masks[target][key]) == int(r['observacion_objetivo_disponible'])
    expected = {(t, (f'2023-07-{d:02}', h)) for t in rules['objetivos'] for d in range(1,8) for h in rules['horas']}
    assert seen == expected
    return len(rows)


def verify_hashes(base):
    manifest = json.loads((base/'SHA256_insumos_y_reglas.json').read_text())
    for name, expected in manifest.items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Hash distinto: '+name)
    return len(manifest)


def run(base=BASE, output=None):
    output = output or base/'tablas'
    output.mkdir(parents=True, exist_ok=True)
    verified = verify_hashes(base)
    rules = json.loads((base/'reglas_comparacion_v1.json').read_text())
    masks, keys, coords = load_masks(base, rules)
    xy = project(coords, rules['proyeccion'])
    prior_n = verify_prior(base, rules, masks, xy)
    all_rows, summaries, details = [], [], []
    for k in rules['alternativas_k']:
        for target in rules['objetivos']:
            rows = []
            for day, hour in keys:
                key = (day, hour)
                available = [c for c in rules['estaciones'] if c != target and masks[c][key]]
                ranked, selected, state, margin, area, polygon = select_case(target, available, xy, k, rules)
                emit = state == 'interior'
                # La referencia sólo se consulta DESPUÉS de decidir selección y emisión.
                reference = masks[target][key]
                distances = [d for d, c in selected]
                row = {'protocolo':rules['protocolo_id'], 'k':k, 'objetivo':target,
                    'fecha':day, 'hora':hour, 'hora00':int(hour == 0),
                    'n_disponibles_sin_objetivo':len(ranked),
                    'disponibles_ordenados':';'.join(c for d,c in ranked),
                    'n_seleccionados':len(selected), 'donantes_seleccionados':';'.join(c for d,c in selected),
                    'distancias_seleccionadas_m_json':json.dumps({c:d for d,c in selected}, separators=(',',':')),
                    'distancia_min_m':min(distances) if distances else None,
                    'distancia_max_m':max(distances) if distances else None,
                    'clase_geometrica':state, 'margen_minimo_aristas_m':margin, 'area_envolvente_m2':area,
                    'envolvente_xy_json':json.dumps(polygon,separators=(',',':')),
                    'emision_posible':int(emit), 'referencia_disponible':int(reference),
                    'evaluable':int(emit and reference), 'emision_sin_referencia':int(emit and not reference),
                    'abstencion':int(not emit), 'motivo_abstencion':'' if emit else state}
                assert target not in row['donantes_seleccionados'].split(';')
                if len(ranked) >= k:
                    assert len(selected) == k
                rows.append(row)
                for order, (distance, donor) in enumerate(selected, 1):
                    details.append({'k':k,'objetivo':target,'fecha':day,'hora':hour,
                        'orden_seleccion':order,'donante':donor,'distancia_m':distance,
                        'conjunto_completo':int(len(selected)==k),'emision_posible':int(emit)})
            counts = collections.Counter(r['clase_geometrica'] for r in rows)
            summary = {'k':k,'objetivo':target,'etiquetas':168,
                'referencias_disponibles':sum(r['referencia_disponible'] for r in rows),
                'emisiones_posibles':sum(r['emision_posible'] for r in rows),
                'evaluables':sum(r['evaluable'] for r in rows),
                'emisiones_sin_referencia':sum(r['emision_sin_referencia'] for r in rows),
                'abstenciones':sum(r['abstencion'] for r in rows),
                'falta_k':counts['donantes_disponibles_menor_k'],
                'geometria_degenerada':counts['sin_geometria_suficiente'],
                'borde':counts['borde'],'exterior':counts['exterior'],
                'cobertura_emision_porcentaje':sum(r['emision_posible'] for r in rows)/168*100,
                'cobertura_evaluable_porcentaje':sum(r['evaluable'] for r in rows)/168*100,
                'evaluables_hora00':sum(r['evaluable'] for r in rows if r['hora']==0)}
            # Rangos temporales del mínimo y máximo por conjunto, no promedio de distancias.
            for scope, subset in [('k_completo',[r for r in rows if r['n_seleccionados']==k]),
                                   ('emitibles',[r for r in rows if r['emision_posible']])]:
                for key in ['distancia_min_m','distancia_max_m']:
                    vals = [r[key] for r in subset]
                    summary[scope+'_'+key+'_min'] = min(vals) if vals else None
                    summary[scope+'_'+key+'_max'] = max(vals) if vals else None
            assert summary['emisiones_posibles']+summary['abstenciones']==168
            assert summary['evaluables']+summary['emisiones_sin_referencia']==summary['emisiones_posibles']
            assert sum(summary[c] for c in ['falta_k','geometria_degenerada','borde','exterior'])==summary['abstenciones']
            summaries.append(summary)
            all_rows.extend(rows)
    write_csv(output/'comparacion_k3_k5.csv', summaries)
    write_csv(output/'listas_k3_k5_2016.csv', all_rows)
    write_csv(output/'distancias_seleccionadas.csv', details)
    for k in rules['alternativas_k']:
        subset = [r for r in all_rows if r['k']==k]
        write_csv(output/f'lista_k{k}_1008.csv', subset)
        write_csv(output/f'casos_evaluables_k{k}.csv', [r for r in subset if r['evaluable']], fields=list(subset[0]))
        write_csv(output/f'emisiones_sin_referencia_k{k}.csv', [r for r in subset if r['emision_sin_referencia']], fields=list(subset[0]))
    if (base/'configuracion_v1.json').exists():
        cfg = json.loads((base/'configuracion_v1.json').read_text())
        expected_hash = cfg['reglas_sha256']
        assert hashlib.sha256((base/'reglas_comparacion_v1.json').read_bytes()).hexdigest()==expected_hash
        selected = [r for r in all_rows if r['k']==cfg['k_principal']]
        write_csv(output/'casos_principales_1008.csv', selected)
        assert [{key:s[key] for key in cfg['conteos_esperados'][0]} for s in summaries if s['k']==cfg['k_principal']] == cfg['conteos_esperados']
    checks = {'protocolo':rules['protocolo_id'],'archivos_insumos_y_reglas_hash_ok':verified,
              'etiquetas_contrastadas_con_viabilidad_previa':prior_n,'listas_locales':len(all_rows),
              'duplicados_listas':len(all_rows)-len({(r['k'],r['objetivo'],r['fecha'],r['hora']) for r in all_rows}),
              'sin_predicciones_ni_errores':True,'resumen':summaries}
    (output/'comprobaciones.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summaries,ensure_ascii=False,indent=2))
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--salida',type=Path,default=BASE/'tablas')
    args = parser.parse_args()
    run(output=args.salida)
