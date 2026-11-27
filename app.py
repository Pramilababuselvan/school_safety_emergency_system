"""
AI-Based School Safety & Real-Time Emergency Alert System
Web Application & REST API Server
--------------------------------------------------------
Lightweight, zero-external-dependency web server built on Python's http.server.
Serves the modern real-time interactive dashboard and handles:
- Live sensor streaming
- Scenario orchestration (chemical leak, fire, smoke, peaceful day)
- Manual sensor overrides via sliders
- Multiclass Logistic Regression classification
- Automatic alert generation and hysteretic auto-clear
- CSV audit log exporting
"""

import os
import json
import urllib.parse
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Dict, Any, List

from emergency_engine import EmergencyEngine, STATE_SAFE, STATE_NORMAL_ALERT, STATE_HIGH_PRIORITY_EMERGENCY
from simulation_stream import get_scenario_steps, generate_continuous_reading

class SafetyAppServer:
    def __init__(self, port: int = 8000):
        self.port = port
        self.engine = EmergencyEngine(model_path="models/safety_logistic_model.joblib")
        
        # Scenario playback state
        self.active_scenario_name = "chemical_leak"
        self.scenario_steps: List[Dict[str, float]] = get_scenario_steps(self.active_scenario_name)
        self.scenario_idx: int = 0
        self.last_reading: Dict[str, float] = self.scenario_steps[0] if self.scenario_steps else {
            "temperature_c": 22.0, "smoke_density_ppm": 4.0, "gas_co_level_ppm": 2.0,
            "sound_noise_db": 55.0, "motion_crowd_density_pct": 30.0, "optical_anomaly_score": 0.10
        }

    def set_scenario(self, scenario_name: str):
        self.active_scenario_name = scenario_name
        self.scenario_steps = get_scenario_steps(scenario_name)
        self.scenario_idx = 0

    def step_simulation(self) -> Dict[str, Any]:
        """
        Advances the orchestrated scenario or loops continuously.
        """
        if self.scenario_steps and self.scenario_idx < len(self.scenario_steps):
            reading = self.scenario_steps[self.scenario_idx]
            self.scenario_idx += 1
        else:
            # Fall back to continuous drifting generator around safe norms
            reading = generate_continuous_reading(self.last_reading)

        self.last_reading = reading
        result = self.engine.process_sensor_reading(reading)
        result["active_scenario"] = self.active_scenario_name
        result["scenario_step"] = self.scenario_idx
        result["scenario_total"] = len(self.scenario_steps)
        result["telemetry_history"] = self.engine.recent_telemetry_history
        result["alert_history"] = self.engine.get_alert_history_list()
        return result

    def process_manual(self, reading: Dict[str, float]) -> Dict[str, Any]:
        """
        Processes a manual user-overridden sensor reading.
        """
        self.last_reading = reading
        result = self.engine.process_sensor_reading(reading)
        result["active_scenario"] = "manual_override"
        result["telemetry_history"] = self.engine.recent_telemetry_history
        result["alert_history"] = self.engine.get_alert_history_list()
        return result

    def reset_system(self):
        self.scenario_idx = 0
        # Force 3 safe readings through to trigger clear
        safe_sample = {
            "temperature_c": 21.5, "smoke_density_ppm": 3.5, "gas_co_level_ppm": 1.8,
            "sound_noise_db": 50.0, "motion_crowd_density_pct": 25.0, "optical_anomaly_score": 0.08
        }
        for _ in range(self.engine.consecutive_safe_required + 1):
            self.engine.process_sensor_reading(safe_sample)


def create_request_handler(app_instance: SafetyAppServer):
    class RequestHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            # Serve files from the project directory
            base_dir = os.path.dirname(os.path.abspath(__file__))
            super().__init__(*args, directory=base_dir, **kwargs)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ["/", "/index.html"]:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                static_file = os.path.join(os.path.dirname(__file__), "static", "index.html")
                with open(static_file, "rb") as f:
                    self.wfile.write(f.read())
                return

            elif path in ["/problem-design", "/design", "/problem_design.html"]:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                static_file = os.path.join(os.path.dirname(__file__), "static", "problem_design.html")
                with open(static_file, "rb") as f:
                    self.wfile.write(f.read())
                return

            elif path == "/api/step":
                res = app_instance.step_simulation()
                self._send_json(res)
                return

            elif path == "/api/export-csv":
                csv_path = app_instance.engine.history_csv_path
                if not os.path.exists(csv_path):
                    # Create empty CSV with headers if missing
                    with open(csv_path, "w", encoding="utf-8") as f:
                        f.write("alert_id,severity_level,severity_name,trigger_time,cleared_time,duration_seconds,status,trigger_reason,temperature_c,smoke_density_ppm,gas_co_level_ppm,sound_noise_db,motion_crowd_density_pct,optical_anomaly_score\n")
                
                self.send_response(200)
                self.send_header("Content-Type", "text/csv")
                self.send_header("Content-Disposition", "attachment; filename=\"school_safety_alert_audit.csv\"")
                self.end_headers()
                with open(csv_path, "rb") as f:
                    self.wfile.write(f.read())
                return

            elif path == "/api/model-info":
                meta_path = "models/model_metadata.json"
                if os.path.exists(meta_path):
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    self._send_json(meta)
                else:
                    self._send_json({"error": "Model metadata not found. Run model_trainer.py first."})
                return

            # Default file serving (e.g. static assets, images)
            return super().do_GET()

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
            payload = json.loads(body) if body else {}

            if path == "/api/manual-reading":
                res = app_instance.process_manual(payload)
                self._send_json(res)
                return

            elif path == "/api/set-scenario":
                scenario = payload.get("scenario", "chemical_leak")
                app_instance.set_scenario(scenario)
                self._send_json({"status": "ok", "scenario": scenario})
                return

            elif path == "/api/reset":
                app_instance.reset_system()
                self._send_json({"status": "reset_complete"})
                return

            self.send_error(404, "Endpoint Not Found")

        def _send_json(self, data: Dict[str, Any], status: int = 200):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            # Suppress noisy standard request logging in console
            pass

    return RequestHandler

def run_server(port: int = 8000):
    app = SafetyAppServer(port=port)
    handler = create_request_handler(app)
    httpd = HTTPServer(("0.0.0.0", port), handler)
    print(f"\n=======================================================")
    print(f" School Safety AI Real-Time Alert Server Running!")
    print(f" Dashboard URL: http://localhost:{port}")
    print(f" Press Ctrl+C to stop the server.")
    print(f"=======================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server gracefully...")
        httpd.server_close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="School Safety Alert Server")
    parser.add_argument("--port", type=int, default=8000, help="Web server port (default: 8000)")
    args = parser.parse_args()

    run_server(args.port)
