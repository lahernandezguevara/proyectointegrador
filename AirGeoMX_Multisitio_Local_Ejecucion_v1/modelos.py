"""NN e IDW p=2. Sin acceso a la observación objetivo ni a archivos."""
import math
from protocolo import reproducir_geometria as geo


def seleccionar(objetivo, valores_donantes, xy, reglas, k=5):
    disponibles = [c for c, v in valores_donantes.items()
                   if c != objetivo and geo.numeric(v)]
    ranking, elegidos, clase, margen, area, poligono = geo.select_case(
        objetivo, disponibles, xy, k, reglas)
    return {'ranking':ranking, 'elegidos':elegidos, 'clase':clase,
            'margen_m':margen, 'area_m2':area, 'poligono':poligono,
            'emitir':clase == 'interior'}


def pesos_idw(elegidos, p=2, tolerancia_cero_m=1e-6):
    if p != 2:
        raise ValueError('El protocolo fija p=2')
    if not elegidos or any(not math.isfinite(d) or d < 0 for d, c in elegidos):
        raise ValueError('Distancias inválidas')
    ceros = [c for d, c in elegidos if d <= tolerancia_cero_m]
    if ceros:
        return {c:1.0/len(ceros) if c in ceros else 0.0 for d, c in elegidos}
    minimo = min(d for d, c in elegidos)
    pesos = {c:(minimo/d)**2 for d, c in elegidos}
    total = math.fsum(pesos.values())
    return {c:w/total for c, w in pesos.items()}


def vecino(elegidos, tolerancia_empate_m=1e-6, tolerancia_cero_m=1e-6):
    ceros = [c for d, c in elegidos if d <= tolerancia_cero_m]
    if ceros:
        return min(ceros)
    minimo = min(d for d, c in elegidos)
    return min(c for d, c in elegidos if d-minimo <= tolerancia_empate_m)


def estimar(objetivo, valores_donantes, xy, reglas, k=5, p=2):
    """El llamador pasa sólo donantes; defensa adicional excluye el código objetivo."""
    if k != 5 or p != 2:
        raise ValueError('El ensayo fija k=5, p=2')
    seleccion = seleccionar(objetivo, valores_donantes, xy, reglas, k)
    resultado = dict(seleccion, vecino=None, pesos_IDW=None, pesos_NN=None,
                     estimacion_NN=None, estimacion_IDW=None)
    if not seleccion['emitir']:
        return resultado
    elegidos = seleccion['elegidos']
    pesos = pesos_idw(elegidos, p, reglas['distancia_cero_m'])
    cercano = vecino(elegidos, reglas['tolerancia_empate_m'], reglas['distancia_cero_m'])
    resultado.update(vecino=cercano, pesos_IDW=pesos,
        pesos_NN={c:float(c == cercano) for d, c in elegidos},
        estimacion_NN=valores_donantes[cercano],
        estimacion_IDW=math.fsum(pesos[c]*valores_donantes[c] for d, c in elegidos))
    return resultado
