"""
AI-Based School Safety & Real-Time Emergency Alert System
Emergency Decision & Auto-Clear Engine
--------------------------------------------------------
Implements the real-time safety monitoring state machine:
- Live multi-sensor ingestion
- Multiclass Logistic Regression inference with confidence scoring
- Incident detection & automatic Alert generation
- Hysteresis & consecutive-cycle verification
- Automatic CLEAR event generation upon safe recovery
- Persistent Alert History logging
"""

import os
import time
import uuid
import datetime
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
import joblib

from data_generator import FEATURE_COLUMNS, LABEL_NAMES

STATE_SAFE = 0
STATE_NORMAL_ALERT = 1
STATE_HIGH_PRIORITY_EMERGENCY = 2

ACTION_PROTOCOLS = {
    STATE_SAFE: [
        "Normal operations maintained.",
        "Routine automated sensor polling active."
    ],
    STATE_NORMAL_ALERT: [
        "[STAFF NOTICE] Notify floor safety warden and maintenance team.",
        "[INSPECTION] Dispatch security officer to verify anomaly location.",
        "[PREPARE] Stand by on localized intercom for further instruction.",
        "[LOG] Record incident telemetry in campus safety log."
    ],
    STATE_HIGH_PRIORITY_EMERGENCY: [
        "[EVACUATION] Activate building strobe sirens & initiate staggered evacuation.",
        "[FIRST RESPONDERS] Automatically dispatch alert to Fire / Police / EMS dispatch.",
        "[HVAC CONTROL] Shutdown ventilation / isolate fire dampers to prevent smoke spread.",
        "[CAMPUS BROADCAST] Trigger push notification alert to staff, parents, and students.",
        "[MUSTERING] Direct students to designated assembly zones A & B."
    ]
}

class AlertRecord:
    def __init__(
        self,
        alert_id: str,
        severity_level: int,
        trigger_reason: str,
        sensor_snapshot: Dict[str, float],
        probabilities: Dict[str, float],
        trigger_time: Optional[datetime.datetime] = None
    ):
        self.alert_id = alert_id
        self.severity_level = severity_level
        self.severity_name = LABEL_NAMES[severity_level]
        self.trigger_reason = trigger_reason
        self.sensor_snapshot = sensor_snapshot
        self.probabilities = probabilities
        self.trigger_time = trigger_time or datetime.datetime.now()
        self.cleared_time: Optional[datetime.datetime] = None
        self.duration_seconds: Optional[float] = None
        self.status = "ACTIVE"
        self.escalated = False

    def escalate_to_emergency(self, reason: str, snapshot: Dict[str, float], probs: Dict[str, float]):
        self.severity_level = STATE_HIGH_PRIORITY_EMERGENCY
        self.severity_name = LABEL_NAMES[STATE_HIGH_PRIORITY_EMERGENCY]
        self.trigger_reason = f"ESCALATED: {reason}"
        self.sensor_snapshot = snapshot
        self.probabilities = probs
        self.escalated = True

    def mark_cleared(self, clear_time: Optional[datetime.datetime] = None):
        self.cleared_time = clear_time or datetime.datetime.now()
        self.duration_seconds = round((self.cleared_time - self.trigger_time).total_seconds(), 1)
        self.status = "CLEARED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "status": self.status,
            "severity_level": self.severity_level,
            "severity_name": self.severity_name,
            "trigger_time": self.trigger_time.strftime("%Y-%m-%d %H:%M:%S"),
            "cleared_time": self.cleared_time.strftime("%Y-%m-%d %H:%M:%S") if self.cleared_time else "--",
            "duration_sec": self.duration_seconds if self.duration_seconds is not None else "--",
            "trigger_reason": self.trigger_reason,
            "max_confidence_pct": round(max(self.probabilities.values()) * 100, 1),
            "probabilities": {k: round(v * 100, 1) for k, v in self.probabilities.items()},
            "sensor_snapshot": self.sensor_snapshot,
            "protocols": ACTION_PROTOCOLS.get(self.severity_level, [])
        }


class EmergencyEngine:
    def __init__(
        self,
        model_path: str = "models/safety_logistic_model.joblib",
        consecutive_safe_required: int = 3,
        history_csv_path: str = "logs/alert_history.csv"
    ):
        self.model_path = model_path
        self.consecutive_safe_required = consecutive_safe_required
        self.history_csv_path = history_csv_path
        os.makedirs(os.path.dirname(history_csv_path) or "logs", exist_ok=True)
        
        self.model = None
        self._load_model()
        
        # State tracking
        self.current_state: int = STATE_SAFE
        self.active_alert: Optional[AlertRecord] = None
        self.consecutive_safe_readings: int = 0
        self.alert_history: List[AlertRecord] = []
        self.recent_telemetry_history: List[Dict[str, Any]] = []
        self._counter: int = 1

    def _load_model(self):
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
        else:
            print(f"Model not found at '{self.model_path}'. Call model_trainer.py first.")
            self.model = None

    def predict_reading(self, sensor_reading: Dict[str, float]) -> Tuple[int, Dict[str, float], str]:
        """
        Runs Logistic Regression inference on a single multi-sensor telemetry sample.
        Returns: (predicted_class, class_probabilities, diagnostic_reason)
        """
        if self.model is None:
            self._load_model()
            if self.model is None:
                raise RuntimeError("Model file is missing or not trained yet.")

        # Prepare 1xN feature vector
        sample_df = pd.DataFrame([[sensor_reading[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        pred_class = int(self.model.predict(sample_df)[0])
        probabilities = self.model.predict_proba(sample_df)[0]

        prob_dict = {
            LABEL_NAMES[i]: float(probabilities[i])
            for i in range(len(probabilities))
        }

        # Analyze which sensor triggered the alert
        reason = self._diagnose_sensor_contributors(sensor_reading, pred_class)
        return pred_class, prob_dict, reason

    def _diagnose_sensor_contributors(self, reading: Dict[str, float], pred_class: int) -> str:
        """
        Pinpoints abnormal physical indicators to generate clear human-readable alerts.
        """
        if pred_class == STATE_SAFE:
            return "All telemetry nominal within safe baseline tolerances."

        anomalies = []
        if reading.get("smoke_density_ppm", 0) > 20:
            anomalies.append(f"Smoke Density {reading['smoke_density_ppm']:.1f} ppm (Threshold: 20)")
        if reading.get("temperature_c", 0) > 30:
            anomalies.append(f"Temperature {reading['temperature_c']:.1f}°C (Threshold: 30°C)")
        if reading.get("gas_co_level_ppm", 0) > 10:
            anomalies.append(f"Toxic CO/Gas {reading['gas_co_level_ppm']:.1f} ppm (Threshold: 10)")
        if reading.get("sound_noise_db", 0) > 75:
            anomalies.append(f"Acoustic Noise {reading['sound_noise_db']:.1f} dB (Threshold: 75 dB)")
        if reading.get("motion_crowd_density_pct", 0) > 65:
            anomalies.append(f"Crowd Density {reading['motion_crowd_density_pct']:.1f}% (Threshold: 65%)")
        if reading.get("optical_anomaly_score", 0) > 0.35:
            anomalies.append(f"Camera Optical Anomaly {reading['optical_anomaly_score']:.2f} (Threshold: 0.35)")

        if not anomalies:
            anomalies.append("Multi-sensor composite anomaly detected by Logistic Regression boundary.")

        return " | ".join(anomalies)

    def process_sensor_reading(self, sensor_reading: Dict[str, float]) -> Dict[str, Any]:
        """
        Primary monitoring cycle function:
        1. Classifies sensor telemetry.
        2. Updates state machine.
        3. Dispatches or clears alerts automatically.
        4. Logs to history.
        """
        predicted_class, probabilities, diagnostic_reason = self.predict_reading(sensor_reading)
        timestamp = datetime.datetime.now()

        event_type = "NOMINAL"
        alert_event_data = None

        # ---------------- STATE TRANSITION LOGIC ----------------
        if predicted_class == STATE_HIGH_PRIORITY_EMERGENCY:
            self.consecutive_safe_readings = 0
            if self.current_state != STATE_HIGH_PRIORITY_EMERGENCY:
                if self.active_alert is not None and self.current_state == STATE_NORMAL_ALERT:
                    # Escalate existing alert
                    self.active_alert.escalate_to_emergency(diagnostic_reason, sensor_reading, probabilities)
                    event_type = "ALERT_ESCALATED_TO_EMERGENCY"
                else:
                    # New high-priority emergency alert
                    alert_id = f"ALT-{timestamp.strftime('%Y%m%d%H%M%S')}-{self._counter:03d}"
                    self._counter += 1
                    self.active_alert = AlertRecord(
                        alert_id=alert_id,
                        severity_level=STATE_HIGH_PRIORITY_EMERGENCY,
                        trigger_reason=diagnostic_reason,
                        sensor_snapshot=sensor_reading,
                        probabilities=probabilities,
                        trigger_time=timestamp
                    )
                    self.alert_history.insert(0, self.active_alert)
                    event_type = "NEW_EMERGENCY_ALERT"
                
                self.current_state = STATE_HIGH_PRIORITY_EMERGENCY
                alert_event_data = self.active_alert.to_dict()

        elif predicted_class == STATE_NORMAL_ALERT:
            self.consecutive_safe_readings = 0
            if self.current_state == STATE_SAFE:
                # New normal alert
                alert_id = f"ALT-{timestamp.strftime('%Y%m%d%H%M%S')}-{self._counter:03d}"
                self._counter += 1
                self.active_alert = AlertRecord(
                    alert_id=alert_id,
                    severity_level=STATE_NORMAL_ALERT,
                    trigger_reason=diagnostic_reason,
                    sensor_snapshot=sensor_reading,
                    probabilities=probabilities,
                    trigger_time=timestamp
                )
                self.alert_history.insert(0, self.active_alert)
                self.current_state = STATE_NORMAL_ALERT
                event_type = "NEW_NORMAL_ALERT"
                alert_event_data = self.active_alert.to_dict()
            elif self.current_state == STATE_HIGH_PRIORITY_EMERGENCY:
                # Emergency subsiding to normal alert
                event_type = "EMERGENCY_SUBSIDING_TO_ALERT"

        elif predicted_class == STATE_SAFE:
            if self.current_state != STATE_SAFE:
                self.consecutive_safe_readings += 1
                event_type = f"SAFE_CYCLE_{self.consecutive_safe_readings}_OF_{self.consecutive_safe_required}"
                
                # Check auto-clear hysteresis condition
                if self.consecutive_safe_readings >= self.consecutive_safe_required:
                    if self.active_alert is not None:
                        self.active_alert.mark_cleared(timestamp)
                        self._persist_alert_to_csv(self.active_alert)
                        alert_event_data = self.active_alert.to_dict()
                        self.active_alert = None
                    
                    self.current_state = STATE_SAFE
                    self.consecutive_safe_readings = 0
                    event_type = "AUTOMATIC_CLEAR"
            else:
                self.consecutive_safe_readings = 0

        # Maintain 60-sample telemetry buffer for real-time charting
        snapshot = {
            "timestamp": timestamp.strftime("%H:%M:%S"),
            "predicted_class": predicted_class,
            "status_label": LABEL_NAMES[predicted_class],
            "state": self.current_state,
            "state_label": LABEL_NAMES[self.current_state],
            "event_type": event_type,
            "probabilities": {k: round(v * 100, 1) for k, v in probabilities.items()},
            "sensors": sensor_reading
        }
        self.recent_telemetry_history.append(snapshot)
        if len(self.recent_telemetry_history) > 60:
            self.recent_telemetry_history.pop(0)

        return {
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_class": predicted_class,
            "predicted_label": LABEL_NAMES[predicted_class],
            "current_system_state": self.current_state,
            "current_state_label": LABEL_NAMES[self.current_state],
            "event_type": event_type,
            "probabilities": {k: round(v * 100, 1) for k, v in probabilities.items()},
            "diagnostic_reason": diagnostic_reason,
            "consecutive_safe_count": self.consecutive_safe_readings,
            "consecutive_safe_required": self.consecutive_safe_required,
            "active_alert": self.active_alert.to_dict() if self.active_alert else None,
            "alert_event_data": alert_event_data,
            "sensors": sensor_reading
        }

    def _persist_alert_to_csv(self, record: AlertRecord):
        """
        Appends closed incident alert records to CSV for permanent audit trail.
        """
        try:
            row = {
                "alert_id": record.alert_id,
                "severity_level": record.severity_level,
                "severity_name": record.severity_name,
                "trigger_time": record.trigger_time.strftime("%Y-%m-%d %H:%M:%S"),
                "cleared_time": record.cleared_time.strftime("%Y-%m-%d %H:%M:%S") if record.cleared_time else "",
                "duration_seconds": record.duration_seconds,
                "status": record.status,
                "trigger_reason": record.trigger_reason,
                "temperature_c": record.sensor_snapshot.get("temperature_c", 0),
                "smoke_density_ppm": record.sensor_snapshot.get("smoke_density_ppm", 0),
                "gas_co_level_ppm": record.sensor_snapshot.get("gas_co_level_ppm", 0),
                "sound_noise_db": record.sensor_snapshot.get("sound_noise_db", 0),
                "motion_crowd_density_pct": record.sensor_snapshot.get("motion_crowd_density_pct", 0),
                "optical_anomaly_score": record.sensor_snapshot.get("optical_anomaly_score", 0)
            }
            df_row = pd.DataFrame([row])
            write_header = not os.path.exists(self.history_csv_path)
            df_row.to_csv(self.history_csv_path, mode="a", header=write_header, index=False)
        except Exception as e:
            print(f"Error persisting alert to CSV: {e}")

    def get_alert_history_list(self) -> List[Dict[str, Any]]:
        return [a.to_dict() for a in self.alert_history]
