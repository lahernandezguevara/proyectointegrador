# AirGeoMX v8: paquete ligero de ejecución

Este paquete contiene la aplicación y los activos locales necesarios para operar sus cuatro secciones: Explorador de calidad del aire, Análisis de contaminantes, Evaluación de modelos, y Cobertura y metodología. Conserva los modelos congelados, métricas y gráficas publicadas; omite predicciones históricas extensas, bases de entrenamiento, respaldos, experimentos auxiliares y wheelhouse.

## Requisitos

Python 3.11.9 y acceso a Internet durante la instalación inicial de dependencias (`pip`). No se descargan datos ni modelos al ejecutar la aplicación.

## Windows (PowerShell)

Extraiga el ZIP; desde la carpeta `AirGeoMX_v8_ejecucion_ligera`, ejecute:

```powershell
py -3.11 -m venv app_zmvm_anual\.venv
app_zmvm_anual\.venv\Scripts\python.exe -m pip install -r app_zmvm_anual\requirements.txt
app_zmvm_anual\.venv\Scripts\python.exe -B app_zmvm_anual\server.py --port 8766
```

## Linux

Extraiga el ZIP; desde la carpeta `AirGeoMX_v8_ejecucion_ligera`, ejecute:

```bash
python3.11 -m venv app_zmvm_anual/.venv
app_zmvm_anual/.venv/bin/python -m pip install -r app_zmvm_anual/requirements.txt
app_zmvm_anual/.venv/bin/python -B app_zmvm_anual/server.py --port 8766
```

Abra [http://127.0.0.1:8766/](http://127.0.0.1:8766/). Para detener el servidor, use Ctrl+C en la terminal.

## Contenido y fuentes

Los datos preparados RAMA 2023 y la geometría INEGI se conservan en sus rutas originales. Los modelos de PM2.5/PM10 y las tablas/gráficas de resultados corresponden a v8, sin reentrenamiento ni recalculo. Consulte `ATRIBUCIONES_Y_LICENCIAS.md` para las fuentes y condiciones de uso. El manifiesto `MANIFIESTO_SHA256.json` permite verificar cada archivo.
