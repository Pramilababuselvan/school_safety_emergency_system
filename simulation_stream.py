"""
AI-Based School Safety & Real-Time Emergency Alert System
Simulation Stream & Incident Scenarios Generator
--------------------------------------------------------
Provides repeatable, scripted multi-sensor emergency incident scenarios
as well as dynamic real-time streams to demonstrate:
- Alert triggering (Normal vs High-Priority)
- Escalation
- Auto-recovery and Automatic CLEAR verification
"""

import time
import random
from typing import Generator, Dict, Any, List

def get_scenario_steps(scenario_name: str) -> List[Dict[str, float]]:
    """
    Returns an orchestrated sequence of multi-sensor readings simulating
    a complete incident lifecycle (Normal -> Hazard -> Recovery -> Auto-Clear).
    """
    steps = []

    if scenario_name == "chemical_leak":
        # Scenario 1: Science Lab Gas Leak (Escalation & Resolution)
        # Phase 1: Safe baseline (3 cycles)
        for _ in range(3):
            steps.append({
                "temperature_c": 21.0 + random.uniform(-0.5, 0.5),
                "smoke_density_ppm": 3.0 + random.uniform(-0.5, 0.5),
                "gas_co_level_ppm": 2.2 + random.uniform(-0.3, 0.3),
                "sound_noise_db": 50.0 + random.uniform(-2, 2),
                "motion_crowd_density_pct": 20.0 + random.uniform(-3, 3),
                "optical_anomaly_score": 0.08 + random.uniform(-0.02, 0.02)
            })
        # Phase 2: Minor gas leak / odor detected (Normal Alert, 3 cycles)
        for _ in range(3):
            steps.append({
                "temperature_c": 22.0 + random.uniform(-0.5, 0.5),
                "smoke_density_ppm": 5.0 + random.uniform(-0.5, 0.5),
                "gas_co_level_ppm": 26.5 + random.uniform(-2, 2),  # Warning level
                "sound_noise_db": 58.0 + random.uniform(-2, 2),
                "motion_crowd_density_pct": 32.0 + random.uniform(-3, 3),
                "optical_anomaly_score": 0.42 + random.uniform(-0.04, 0.04)
            })
        # Phase 3: Major Toxic Gas Rupture (High-Priority Emergency, 4 cycles)
        for _ in range(4):
            steps.append({
                "temperature_c": 23.5 + random.uniform(-0.5, 0.5),
                "smoke_density_ppm": 12.0 + random.uniform(-1, 1),
                "gas_co_level_ppm": 74.0 + random.uniform(-5, 5),  # High danger
                "sound_noise_db": 88.0 + random.uniform(-3, 3),   # Emergency alarm sounding
                "motion_crowd_density_pct": 78.0 + random.uniform(-4, 4), # Students evacuating
                "optical_anomaly_score": 0.82 + random.uniform(-0.05, 0.05)
            })
        # Phase 4: Hazmat isolation & exhaust fans active -> Values drop back to safe (4 cycles)
        for _ in range(4):
            steps.append({
                "temperature_c": 21.2 + random.uniform(-0.4, 0.4),
                "smoke_density_ppm": 3.8 + random.uniform(-0.5, 0.5),
                "gas_co_level_ppm": 3.1 + random.uniform(-0.5, 0.5),  # Safely cleared
                "sound_noise_db": 49.0 + random.uniform(-2, 2),
                "motion_crowd_density_pct": 14.0 + random.uniform(-2, 2),
                "optical_anomaly_score": 0.09 + random.uniform(-0.02, 0.02)
            })

    elif scenario_name == "cafeteria_smoke":
        # Scenario 2: Burnt Food / Minor Kitchen Smoke Flare-up (Normal Alert & Auto-Clear)
        # Phase 1: Normal Lunchtime (3 cycles)
        for _ in range(3):
            steps.append({
                "temperature_c": 24.0 + random.uniform(-0.5, 0.5),
                "smoke_density_ppm": 8.0 + random.uniform(-1, 1),
                "gas_co_level_ppm": 3.0 + random.uniform(-0.5, 0.5),
                "sound_noise_db": 71.0 + random.uniform(-2, 2),
                "motion_crowd_density_pct": 62.0 + random.uniform(-4, 4),
                "optical_anomaly_score": 0.16 + random.uniform(-0.03, 0.03)
            })
        # Phase 2: Smoke haze from oven (Normal Alert, 4 cycles)
        for _ in range(4):
            steps.append({
                "temperature_c": 31.0 + random.uniform(-1, 1),
                "smoke_density_ppm": 38.0 + random.uniform(-3, 3), # Moderate smoke
                "gas_co_level_ppm": 5.5 + random.uniform(-0.8, 0.8),
                "sound_noise_db": 74.0 + random.uniform(-2, 2),
                "motion_crowd_density_pct": 65.0 + random.uniform(-3, 3),
                "optical_anomaly_score": 0.46 + random.uniform(-0.04, 0.04)
            })
        # Phase 3: Oven unplugged, ventilation cleared -> Safe (4 cycles)
        for _ in range(4):
            steps.append({
                "temperature_c": 23.5 + random.uniform(-0.5, 0.5),
                "smoke_density_ppm": 7.5 + random.uniform(-1, 1), # Safe
                "gas_co_level_ppm": 2.8 + random.uniform(-0.4, 0.4),
                "sound_noise_db": 68.0 + random.uniform(-2, 2),
                "motion_crowd_density_pct": 58.0 + random.uniform(-3, 3),
                "optical_anomaly_score": 0.15 + random.uniform(-0.02, 0.02)
            })

    elif scenario_name == "fire_emergency":
        # Scenario 3: Structural Fire Outbreak
        # Phase 1: Safe baseline (2 cycles)
        for _ in range(2):
            steps.append({
                "temperature_c": 22.0 + random.uniform(-0.5, 0.5),
                "smoke_density_ppm": 4.0 + random.uniform(-0.5, 0.5),
                "gas_co_level_ppm": 2.0 + random.uniform(-0.3, 0.3),
                "sound_noise_db": 53.0 + random.uniform(-2, 2),
                "motion_crowd_density_pct": 28.0 + random.uniform(-3, 3),
                "optical_anomaly_score": 0.11 + random.uniform(-0.02, 0.02)
            })
        # Phase 2: Active Fire (High-Priority Emergency, 4 cycles)
        for _ in range(4):
            steps.append({
                "temperature_c": 76.0 + random.uniform(-4, 6),
                "smoke_density_ppm": 95.0 + random.uniform(-8, 12),
                "gas_co_level_ppm": 48.0 + random.uniform(-4, 6),
                "sound_noise_db": 102.0 + random.uniform(-3, 4), # Sirens + panic
                "motion_crowd_density_pct": 89.0 + random.uniform(-4, 4),
                "optical_anomaly_score": 0.94 + random.uniform(-0.03, 0.03)
            })
        # Phase 3: Fire extinguished, cooled down (4 cycles)
        for _ in range(4):
            steps.append({
                "temperature_c": 24.0 + random.uniform(-1, 1),
                "smoke_density_ppm": 6.0 + random.uniform(-1, 1),
                "gas_co_level_ppm": 3.0 + random.uniform(-0.5, 0.5),
                "sound_noise_db": 54.0 + random.uniform(-3, 3),
                "motion_crowd_density_pct": 18.0 + random.uniform(-3, 3),
                "optical_anomaly_score": 0.12 + random.uniform(-0.03, 0.03)
            })

    else:
        # Default: Routine peaceful school hour
        for _ in range(8):
            steps.append({
                "temperature_c": 21.5 + random.uniform(-0.8, 0.8),
                "smoke_density_ppm": 4.2 + random.uniform(-0.6, 0.6),
                "gas_co_level_ppm": 2.1 + random.uniform(-0.4, 0.4),
                "sound_noise_db": 52.0 + random.uniform(-3, 3),
                "motion_crowd_density_pct": 26.0 + random.uniform(-4, 4),
                "optical_anomaly_score": 0.09 + random.uniform(-0.02, 0.02)
            })

    return steps

def generate_continuous_reading(previous: Dict[str, float] = None) -> Dict[str, float]:
    """
    Generates a smoothly drifting telemetry sample around safe campus norms,
    with an occasional slight spike to test responsiveness.
    """
    if previous is None:
        return {
            "temperature_c": 22.0,
            "smoke_density_ppm": 4.0,
            "gas_co_level_ppm": 2.0,
            "sound_noise_db": 54.0,
            "motion_crowd_density_pct": 30.0,
            "optical_anomaly_score": 0.10
        }

    # Smooth random walk
    def drift(val, target, step_size, min_val, max_val):
        d = random.uniform(-step_size, step_size) + 0.15 * (target - val)
        return max(min_val, min(max_val, val + d))

    return {
        "temperature_c": round(drift(previous.get("temperature_c", 22.0), 22.0, 0.4, 18.0, 28.0), 1),
        "smoke_density_ppm": round(drift(previous.get("smoke_density_ppm", 4.0), 4.0, 0.5, 0.5, 14.0), 1),
        "gas_co_level_ppm": round(drift(previous.get("gas_co_level_ppm", 2.0), 2.0, 0.3, 0.2, 7.0), 1),
        "sound_noise_db": round(drift(previous.get("sound_noise_db", 54.0), 55.0, 1.8, 42.0, 70.0), 1),
        "motion_crowd_density_pct": round(drift(previous.get("motion_crowd_density_pct", 30.0), 30.0, 2.5, 10.0, 60.0), 1),
        "optical_anomaly_score": round(drift(previous.get("optical_anomaly_score", 0.10), 0.10, 0.02, 0.01, 0.25), 3)
    }
