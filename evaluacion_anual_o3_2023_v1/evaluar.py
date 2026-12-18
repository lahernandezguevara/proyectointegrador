"""Evaluación anual por meses recuperables; usa sólo la base local verificada."""
import argparse
import csv
from datetime import date, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / 'AirGeoMX_Multisitio_Local_Ejecucion_v1'
sys.path.insert(0, str(OLD))
from modelos import pesos_idw, vecino  # código comprobado del reinicio
from protocolo import reproducir_geometria as geo

BASE = ROOT / 'base_anual_2023/base_o3_2023.csv'
DECISIONS = ROOT / 'diagnostico_red_anual_2023/decisiones_estaciones.csv'
NETWORK = ROOT / 'diagnostico_red_anual_2023/configuracion_red.json'
RULES = OLD / 'protocolo/reglas_comparacion_v1.json'
CONFIG = HERE / 'configuracion_fijada.json'
FIELDS = ['version','mes','fecha','hora','objetivo_uid','objetivo_codigo','red_objetivo',
          'fuente_objetivo','referencia_id_original','referencia_disponible','observacion_ppm',
          'disponibles_ordenados_uid','seleccionados_uid','donantes_json','n_disponibles',
          'n_seleccionados','clase_geometrica','margen_m','area_m2','emision','evaluable',
          'emision_sin_referencia','abstencion','motivo_abstencion','distancia_1_m',
          'distancia_5_m','vecino_nn_uid','pred_nn_ppm','pred_idw_p2_ppm','error_nn_ppm',
          'error_idw_p2_ppm']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def setup():
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    for label, path in [('base',BASE),('decisiones',DECISIONS),('red',NETWORK),('reglas',RULES)]:
        if sha(path) != cfg['sha256_insumos'][label]:
            raise ValueError('Hash de insumo cambió: ' + label)
    for label, rel in cfg['codigo'].items():
        if sha(ROOT / rel['ruta']) != rel['sha256']:
            raise ValueError('Versión de código cambió: ' + label)
    network = json.loads(NETWORK.read_text(encoding='utf-8'))
    rules = json.loads(RULES.read_text(encoding='utf-8'))
    rows = {r['estacion_uid']:r for r in read_csv(DECISIONS)}
    stations = cfg['estaciones']
    assert [s['uid'] for s in stations] == network['principal']
    assert len(stations) == 32 and all(rows[s['uid']]['decision'] == 'principal' for s in stations)
    assert len({s['codigo'] for s in stations}) == 32
    assert all(rows[s['uid']]['codigo'] == s['codigo'] for s in stations)
    assert cfg['k'] == 5 and cfg['p'] == 2 and cfg['reglas_sha256'] == sha(RULES)
    coords = {s['codigo']:{'latitud':float(rows[s['uid']]['latitud_ficha']),
                           'longitud':float(rows[s['uid']]['longitud_ficha'])} for s in stations}
    xy = geo.project(coords, rules['proyeccion'])
    assert all(all(math.isfinite(v) for v in point) for point in xy.values())
    return cfg, stations, rows, rules, xy


def load_base(stations):
    """Carga referencias sólo para anexarlas después de la selección geométrica."""
    uid_to_j = {s['uid']:j for j,s in enumerate(stations)}
    values = np.full((8760,32), np.nan, dtype=np.float64)
    original_ids = np.empty((8760,32), dtype=object)
    seen = np.zeros((8760,32), dtype=bool)
    first = date(2023,1,1)
    for r in read_csv(BASE):
        j = uid_to_j.get(r['estacion_uid'])
        if j is None:
            continue
        i = (date.fromisoformat(r['fecha_publicada'])-first).days*24 + int(r['hora_publicada'])
        if not 0 <= i < 8760 or seen[i,j]:
            raise ValueError('Etiqueta o duplicado: '+r['estacion_uid'])
        seen[i,j] = True
        original_ids[i,j] = r['id_registro_original']
        if r['concentracion_ppm']:
            value = float(r['concentracion_ppm'])
            if not math.isfinite(value):
                raise ValueError('Valor no finito')
            values[i,j] = value
    if not seen.all():
        raise ValueError('Malla anual incompleta')
    return values, original_ids


def month_indices(month):
    start = (date(2023,month,1)-date(2023,1,1)).days*24
    end_date = date(2024,1,1) if month == 12 else date(2023,month+1,1)
    end = (end_date-date(2023,1,1)).days*24
    return range(start,end)


def decide(target, donor_codes, availability, xy, rules):
    """No recibe valor ni máscara del objetivo; excluye identidad antes de ordenar."""
    available = [c for c in donor_codes if availability[c]]
    ranking, selected, state, margin, area, _ = geo.select_case(target,available,xy,5,rules)
    return ranking, selected, state, margin, area


def calculate_month(month, cfg, stations, decisions, rules, xy, values, original_ids):
    codes = [s['codigo'] for s in stations]
    code_uid = {s['codigo']:s['uid'] for s in stations}
    code_j = {c:j for j,c in enumerate(codes)}
    folder = HERE/'bloques'/f'2023-{month:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    final = folder/'predicciones.csv'
    manifest = folder/'manifiesto.json'
    signature = cfg['firma_sha256']
    if final.exists() and manifest.exists():
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        if saved['configuracion_sha256'] == signature and saved['predicciones_sha256'] == sha(final):
            print(f'2023-{month:02d}: bloque verificado, se conserva',flush=True)
            return
        raise ValueError('Bloque existente no coincide: '+str(folder))
    if final.exists() or manifest.exists():
        raise ValueError('Bloque incompleto, inspeccionar antes de reanudar: '+str(folder))
    temp = folder/'predicciones.csv.partial'
    if temp.exists():
        temp.unlink()
    counts = {'filas':0,'emisiones':0,'evaluables':0,'emisiones_sin_referencia':0,'abstenciones':0}
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        for j,s in enumerate(stations):
            target = s['codigo']; uid = s['uid']
            donor_codes = [c for c in codes if c != target]
            cache = {}
            for i in month_indices(month):
                mask = np.isfinite(values[i])
                # Clave sólo de disponibilidad donante; la referencia no participa.
                pattern = bytes(int(mask[code_j[c]]) for c in donor_codes)
                if pattern not in cache:
                    available = {c:bool(mask[code_j[c]]) for c in donor_codes}
                    cache[pattern] = decide(target,donor_codes,available,xy,rules)
                ranking, selected, state, margin, area = cache[pattern]
                emit = state == 'interior'
                weights = pesos_idw(selected,2,rules['distancia_cero_m']) if emit else None
                nearest = vecino(selected,rules['tolerancia_empate_m'],rules['distancia_cero_m']) if emit else None
                pred_nn = float(values[i,code_j[nearest]]) if emit else None
                pred_idw = math.fsum(weights[c]*float(values[i,code_j[c]]) for d,c in selected) if emit else None
                # La referencia se consulta sólo después de fijar caso y estimaciones.
                observation = float(values[i,j]) if mask[j] else None
                evaluable = emit and observation is not None
                day = date(2023,1,1)+timedelta(days=i//24)
                trace = [{'uid':code_uid[c],'codigo':c,'id_registro_original':original_ids[i,code_j[c]],
                          'valor_ppm':float(values[i,code_j[c]]),'distancia_m':d,
                          'peso_nn':float(c==nearest) if emit else None,
                          'peso_idw_p2':weights[c] if emit else None} for d,c in selected]
                row = dict(version=cfg['id'],mes=f'2023-{month:02d}',fecha=day.isoformat(),hora=i%24,
                    objetivo_uid=uid,objetivo_codigo=target,red_objetivo=decisions[uid]['red'],
                    fuente_objetivo=decisions[uid]['fuente_anual'],referencia_id_original=original_ids[i,j],
                    referencia_disponible=int(observation is not None),observacion_ppm=observation,
                    disponibles_ordenados_uid=';'.join(code_uid[c] for d,c in ranking),
                    seleccionados_uid=';'.join(code_uid[c] for d,c in selected),
                    donantes_json=json.dumps(trace,ensure_ascii=False,separators=(',',':')),
                    n_disponibles=len(ranking),n_seleccionados=len(selected),clase_geometrica=state,
                    margen_m=margin,area_m2=area,emision=int(emit),evaluable=int(evaluable),
                    emision_sin_referencia=int(emit and not evaluable),abstencion=int(not emit),
                    motivo_abstencion='' if emit else state,distancia_1_m=selected[0][0] if selected else None,
                    distancia_5_m=selected[4][0] if len(selected)==5 else None,
                    vecino_nn_uid=code_uid[nearest] if emit else '',pred_nn_ppm=pred_nn,
                    pred_idw_p2_ppm=pred_idw,error_nn_ppm=pred_nn-observation if evaluable else None,
                    error_idw_p2_ppm=pred_idw-observation if evaluable else None)
                writer.writerow(row)
                counts['filas']+=1; counts['emisiones']+=emit; counts['evaluables']+=evaluable
                counts['emisiones_sin_referencia']+=emit and not evaluable; counts['abstenciones']+=not emit
    os.replace(temp,final)
    manifest.write_text(json.dumps({'mes':f'2023-{month:02d}','configuracion_sha256':signature,
        'predicciones_sha256':sha(final),'conteos':counts},indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'2023-{month:02d}: {counts}',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mes',type=int,choices=range(1,13),nargs='*')
    args=parser.parse_args()
    cfg,stations,decisions,rules,xy=setup()
    values,original_ids=load_base(stations)
    for month in args.mes or range(1,13):
        calculate_month(month,cfg,stations,decisions,rules,xy,values,original_ids)

if __name__=='__main__':
    main()
