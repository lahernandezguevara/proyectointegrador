"""Servidor local sin dependencias externas: python server.py."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.parse import unquote

from data import AnnualData, SampleData

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
DATA = AnnualData()
SAMPLES = SampleData(DATA)
RAMA = None


def rama_service():
    global RAMA
    if RAMA is None:
        from rama_2023 import Rama2023
        RAMA = Rama2023()
    return RAMA


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type="application/json; charset=utf-8"):
        raw = (json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
               if isinstance(body, (dict, list)) else body)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        if path == "/api/rama/catalog":
            return self.rama_get(lambda service: service.catalog())
        if path == "/api/rama/availability":
            query = parse_qs(url.query)
            return self.rama_get(lambda service: service.availability(
                query.get("pollutant", [""])[0], query.get("period", ["year"])[0]))
        if path == "/api/rama/series":
            try:
                query = parse_qs(url.query)
                return self.rama_get(lambda service: service.series(
                    query.get("pollutant", [""])[0], query.get("station", [""])[0],
                    query.get("period", [""])[0], query.get("date", [""])[0]))
            except (ValueError, KeyError, IndexError) as exc:
                return self.reply(400, {"error": str(exc)})
        if path == "/api/rama/analysis":
            try:
                query = parse_qs(url.query)
                return self.rama_get(lambda service: service.analysis(
                    query.get("station", ["ALL"])[0], query.get("period", ["year"])[0],
                    query.get("date", ["2023-01-01"])[0], query.get("x", ["O3"])[0],
                    query.get("y", ["PM2.5"])[0]))
            except (ValueError, KeyError, IndexError) as exc:
                return self.reply(400, {"error": str(exc)})
        if path == "/api/rama/map":
            try:
                query = parse_qs(url.query)
                return self.rama_get(lambda service: service.map_points(
                    query.get("pollutant", [""])[0], query.get("date", [""])[0],
                    int(query.get("hora_original", [""])[0]), DATA.municipality))
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                return self.reply(400, {"error": str(exc)})
        if path == "/api/particles/evaluation":
            return self.rama_get(lambda service: service.evaluation())
        if path.startswith("/api/particles/plot/"):
            try:
                filename = unquote(path.rsplit("/", 1)[-1])
                plot = rama_service().plot_path(filename)
                return self.reply(200, plot.read_bytes(), "image/png")
            except ValueError as exc:
                return self.reply(404, {"error": str(exc)})
            except Exception as exc:
                return self.reply(503, {"error": f"No se pudo cargar la gráfica local: {exc}"})
        if path == "/api/map":
            return self.reply(200, DATA.map_data())
        if path == "/api/catalog":
            return self.reply(200, SAMPLES.metadata())
        if path == "/api/metrics":
            return self.reply(200, DATA.metrics_data())
        if path == "/api/station-series":
            try:
                query = parse_qs(url.query)
                return self.reply(200, SAMPLES.get_series(query['pollutant'][0], query['station'][0], query['date'][0]))
            except (ValueError, KeyError, IndexError) as exc:
                return self.reply(400, {'error': str(exc)})
        if path == "/api/evaluation":
            try:
                pollutant = parse_qs(url.query).get('pollutant', ['O3'])[0]
                if pollutant == 'O3':
                    return self.reply(200, {'pollutant': 'O3', 'annual': True, **DATA.metrics_data()})
                return self.reply(200, SAMPLES.evaluation(pollutant))
            except ValueError as exc:
                return self.reply(400, {'error': str(exc)})
        if path == "/api/support":
            try:
                query = parse_qs(url.query)
                pollutant = query.get('pollutant', ['O3'])[0]
                period = query.get('period', ['2023'])[0]
                if pollutant == 'O3':
                    return self.reply(200, {'pollutant': 'O3', 'unit': 'ppm', **DATA.support_data(period)})
                return self.reply(200, SAMPLES.support_data(pollutant, period))
            except ValueError as exc:
                return self.reply(400, {'error': str(exc)})
        files = {"/": ("index.html", "text/html; charset=utf-8"),
                 "/style.css": ("style.css", "text/css; charset=utf-8"),
                 "/app.js": ("app.js", "application/javascript; charset=utf-8")}
        if path not in files:
            return self.reply(404, {"error": "No encontrado"})
        filename, content_type = files[path]
        return self.reply(200, (STATIC / filename).read_bytes(), content_type)

    def do_POST(self):
        request_path = urlparse(self.path).path
        if request_path not in {"/api/estimate", "/api/rama/estimate", "/api/rama/hybrid-estimate"}:
            return self.reply(404, {"error": "No encontrado"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 4096:
                raise ValueError("Tamaño de solicitud inválido")
            payload = json.loads(self.rfile.read(length))
            if request_path == "/api/rama/hybrid-estimate":
                return self.rama_get(lambda service: self.hybrid_result(service, payload))
            if request_path == "/api/rama/estimate":
                return self.rama_get(lambda service: service.estimate(
                    payload.get("target", ""), payload.get("station", ""),
                    payload.get("date", ""), payload.get("hora_original")))
            pollutant = payload.get('pollutant', 'O3')
            if pollutant == 'O3':
                result = DATA.estimate(payload["date"], int(payload["hour"]), payload["mode"],
                                       lat=float(payload["lat"]) if payload.get("lat") is not None else None,
                                       lon=float(payload["lon"]) if payload.get("lon") is not None else None,
                                       target=payload.get("target"))
                result.update({'pollutant': 'O3', 'unit': 'ppm', 'network_stations': 32})
            else:
                result = SAMPLES.estimate(pollutant, payload["date"], int(payload["hour"]), payload["mode"],
                                          lat=float(payload["lat"]) if payload.get("lat") is not None else None,
                                          lon=float(payload["lon"]) if payload.get("lon") is not None else None,
                                          target=payload.get("target"))
            self.reply(200, result)
        except (ValueError, KeyError, TypeError) as exc:
            self.reply(400, {"error": str(exc)})

    @staticmethod
    def hybrid_result(service, payload):
        target = payload.get("target", "")
        result = service.hybrid_estimate(target, payload.get("station", ""),
                                         payload.get("date", ""), payload.get("hora_original"))
        result["observed_level"] = service.concentration_level(target, result.get("observed"))
        result["estimate_level"] = service.concentration_level(target, result.get("estimate"))
        return result

    def rama_get(self, operation):
        try:
            return self.reply(200, operation(rama_service()))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            return self.reply(400, {"error": str(exc)})
        except Exception as exc:
            return self.reply(503, {"error": f"RAMA/modelos locales no disponibles: {exc}"})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true", help="Abrir el navegador después de iniciar")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"AirGeoMX ZMVM anual: http://127.0.0.1:{args.port}", flush=True)
    if args.open:
        import webbrowser
        webbrowser.open(f"http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

