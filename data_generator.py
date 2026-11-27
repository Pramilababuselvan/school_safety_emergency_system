"""
AI-Based School Safety & Real-Time Emergency Alert System
Synthetic Sensor Data Generator
--------------------------------------------------------
Generates physically realistic multi-sensor telemetry for school/campus safety monitoring:
1. Temperature (°C)
2. Smoke Density (ppm)
3. Carbon Monoxide / Gas Level (ppm)
4. Sound Noise Level (dB)
5. Motion / Crowd Density (%)
6. Optical Anomaly Score (0.0 to 1.0 from simulated camera CV feeds)

Labels:
  0 — Safe
  1 — Normal Alert (Investigate / Caution)
  2 — High-Priority Emergency (Evacuate / First Responders)
"""

import numpy as np
import pandas as pd
import os

FEATURE_COLUMNS = [
    "temperature_c",
    "smoke_density_ppm",
    "gas_co_level_ppm",
    "sound_noise_db",
    "motion_crowd_density_pct",
    "optical_anomaly_score"
]

TARGET_COLUMN = "safety_status"
LABEL_NAMES = {
    0: "Safe",
    1: "Normal Alert",
    2: "High-Priority Emergency"
}

def generate_sensor_dataset(n_samples: int = 6000, random_state: int = 42) -> pd.DataFrame:
    """
    Generates a balanced-to-realistic dataset reflecting regular school routines,
    mild safety alerts (e.g., burnt toast, noisy corridor, minor solvent odor),
    and severe emergencies (e.g., fire, toxic gas leak, panic stampede, violent breach).
    """
    rng = np.random.default_rng(random_state)
    
    # Target distribution: 60% Safe, 25% Normal Alert, 15% High-Priority Emergency
    n_safe = int(n_samples * 0.60)
    n_alert = int(n_samples * 0.25)
    n_emergency = n_samples - n_safe - n_alert
    
    records = []

    # ---------------- 0: SAFE SAMPLES ----------------
    # Routine campus conditions: quiet study, passing period, cafeteria lunch, outdoor sports
    for _ in range(n_safe):
        # Varying environments
        mode = rng.choice(["classroom", "cafeteria_lunch", "lab_normal", "hallway"])
        
        if mode == "classroom":
            temp = rng.normal(21.5, 1.2)
            smoke = rng.normal(3.5, 1.5)
            gas = rng.normal(1.8, 0.8)
            sound = rng.normal(52.0, 4.0)
            crowd = rng.normal(25.0, 6.0)
            optical = rng.normal(0.08, 0.04)
        elif mode == "cafeteria_lunch":
            temp = rng.normal(24.0, 1.5)
            smoke = rng.normal(9.0, 3.0)  # Minor cooking haze
            gas = rng.normal(3.0, 1.2)
            sound = rng.normal(72.0, 5.0)  # High noise is normal in cafeteria
            crowd = rng.normal(65.0, 8.0)  # High density is normal in lunchroom
            optical = rng.normal(0.18, 0.06)
        elif mode == "lab_normal":
            temp = rng.normal(20.5, 1.0)
            smoke = rng.normal(4.0, 1.5)
            gas = rng.normal(4.5, 1.5)
            sound = rng.normal(48.0, 3.5)
            crowd = rng.normal(18.0, 5.0)
            optical = rng.normal(0.10, 0.05)
        else: # hallway passing period
            temp = rng.normal(22.0, 1.5)
            smoke = rng.normal(5.0, 2.0)
            gas = rng.normal(2.5, 1.0)
            sound = rng.normal(68.0, 5.0)
            crowd = rng.normal(55.0, 10.0)
            optical = rng.normal(0.15, 0.05)
            
        records.append({
            "temperature_c": np.clip(temp, 16.0, 29.0),
            "smoke_density_ppm": np.clip(smoke, 0.0, 18.0),
            "gas_co_level_ppm": np.clip(gas, 0.0, 8.0),
            "sound_noise_db": np.clip(sound, 38.0, 78.0),
            "motion_crowd_density_pct": np.clip(crowd, 5.0, 75.0),
            "optical_anomaly_score": np.clip(optical, 0.0, 0.32),
            "safety_status": 0
        })

    # ---------------- 1: NORMAL ALERT SAMPLES ----------------
    # Abnormal conditions requiring staff verification: burnt toast, localized smoke,
    # HVAC malfunction heat, hallway squabble/commotion, mild chemical odor
    for _ in range(n_alert):
        incident_type = rng.choice(["minor_smoke", "hvac_overheat", "hallway_commotion", "solvent_odor", "bottleneck"])
        
        # Baseline normal with specific elevated parameters
        temp = rng.normal(23.0, 2.0)
        smoke = rng.normal(6.0, 2.0)
        gas = rng.normal(3.0, 1.0)
        sound = rng.normal(58.0, 6.0)
        crowd = rng.normal(35.0, 10.0)
        optical = rng.normal(0.20, 0.06)
        
        if incident_type == "minor_smoke":
            smoke = rng.normal(34.0, 6.0)
            temp = rng.normal(28.0, 3.0)
            optical = rng.normal(0.42, 0.07)
        elif incident_type == "hvac_overheat":
            temp = rng.normal(38.0, 3.5)
            optical = rng.normal(0.35, 0.06)
        elif incident_type == "hallway_commotion":
            sound = rng.normal(83.0, 4.0)
            crowd = rng.normal(74.0, 5.0)
            optical = rng.normal(0.52, 0.08)
        elif incident_type == "solvent_odor":
            gas = rng.normal(24.0, 5.0)
            optical = rng.normal(0.38, 0.08)
        elif incident_type == "bottleneck":
            crowd = rng.normal(80.0, 4.0)
            sound = rng.normal(78.0, 4.0)
            optical = rng.normal(0.46, 0.07)
            
        records.append({
            "temperature_c": np.clip(temp, 18.0, 46.0),
            "smoke_density_ppm": np.clip(smoke, 2.0, 55.0),
            "gas_co_level_ppm": np.clip(gas, 1.0, 35.0),
            "sound_noise_db": np.clip(sound, 45.0, 91.0),
            "motion_crowd_density_pct": np.clip(crowd, 15.0, 85.0),
            "optical_anomaly_score": np.clip(optical, 0.30, 0.68),
            "safety_status": 1
        })

    # ---------------- 2: HIGH-PRIORITY EMERGENCY SAMPLES ----------------
    # Severe emergencies: active structural fire, toxic gas leak, panic stampede, violent intrusion
    for _ in range(n_emergency):
        emergency_type = rng.choice(["fire_hazard", "toxic_gas_leak", "panic_stampede", "physical_security_breach"])
        
        temp = rng.normal(24.0, 3.0)
        smoke = rng.normal(8.0, 3.0)
        gas = rng.normal(3.0, 1.5)
        sound = rng.normal(60.0, 8.0)
        crowd = rng.normal(40.0, 12.0)
        optical = rng.normal(0.30, 0.10)
        
        if emergency_type == "fire_hazard":
            temp = rng.normal(68.0, 12.0)
            smoke = rng.normal(88.0, 18.0)
            sound = rng.normal(92.0, 6.0) # Alarms sounding
            crowd = rng.normal(82.0, 8.0)
            optical = rng.normal(0.86, 0.08)
        elif emergency_type == "toxic_gas_leak":
            gas = rng.normal(68.0, 16.0)
            smoke = rng.normal(25.0, 8.0)
            sound = rng.normal(85.0, 7.0)
            optical = rng.normal(0.72, 0.09)
        elif emergency_type == "panic_stampede":
            sound = rng.normal(104.0, 7.0) # Screams, loud cries
            crowd = rng.normal(94.0, 4.0)  # Crush density
            optical = rng.normal(0.88, 0.07)
        elif emergency_type == "physical_security_breach":
            sound = rng.normal(98.0, 8.0)
            optical = rng.normal(0.92, 0.05) # Detected weapon / active aggression
            crowd = rng.normal(88.0, 6.0)
            
        records.append({
            "temperature_c": np.clip(temp, 22.0, 98.0),
            "smoke_density_ppm": np.clip(smoke, 5.0, 150.0),
            "gas_co_level_ppm": np.clip(gas, 2.0, 120.0),
            "sound_noise_db": np.clip(sound, 50.0, 125.0),
            "motion_crowd_density_pct": np.clip(crowd, 20.0, 100.0),
            "optical_anomaly_score": np.clip(optical, 0.65, 1.0),
            "safety_status": 2
        })

    df = pd.DataFrame(records)
    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return df

def save_default_dataset(output_dir: str = "data") -> str:
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, "school_safety_dataset.csv")
    df = generate_sensor_dataset(n_samples=6000, random_state=42)
    df.to_csv(file_path, index=False)
    print(f"Generated synthetic school safety dataset with {len(df)} samples at '{file_path}'.")
    print(f"Class counts:\n{df['safety_status'].value_counts().rename(index=LABEL_NAMES)}")
    return file_path

if __name__ == "__main__":
    save_default_dataset()
