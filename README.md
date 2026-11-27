# AI-Based School Safety & Real-Time Emergency Alert System
### Major Project Starter using Multiclass Logistic Regression

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Model: Multinomial Logistic Regression](https://img.shields.io/badge/Algorithm-Multinomial%20Logistic%20Regression-success.svg)](https://scikit-learn.org/)
[![License: Academic Use](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)
[![Status: Complete Prototype](https://img.shields.io/badge/Status-Fully%20Functional-brightgreen.svg)]()

---

## 📌 Executive Summary & Problem Statement

Schools and educational institutions face distinct safety hazards that require rapid detection and nuanced response triage:
- **Thermal & Fire Hazards**: Cafeteria oven flare-ups, chemistry lab open-flame accidents, electrical panel fires.
- **Atmospheric & Toxic Hazards**: Science lab solvent vapor buildup, carbon monoxide from faulty heating systems, industrial gas leaks.
- **Physical & Security Disturbances**: Stampedes during sudden evacuation or panic, violent intrusions, and corridor congestion bottlenecks.

Traditional school safety systems suffer from two major flaws:
1. **Isolated Single-Threshold False Alarms**: A burnt bagel in a teacher's lounge triggers building-wide sprinklers and fire alarms, causing unnecessary disruption. Conversely, a noisy pep rally in the gym may mask an acoustic cry for help.
2. **Lack of Automated Multi-Sensor Correlation & Hysteretic Clearing**: Isolated alarms lack contextual intelligence and require slow, manual resets even after conditions return to normal.

### The AI-Based Solution
This project implements a complete, end-to-end prototype using **Multiclass (Multinomial) Logistic Regression** to fuse 6 real-time physical telemetry parameters and classify campus safety into three operational levels:
- `0 — Safe`: Routine educational operations (telemetry nominal).
- `1 — Normal Alert`: Warning / Anomaly requiring staff investigation (e.g. localized toaster smoke, hallway squabble).
- `2 — High-Priority Emergency`: Critical hazard requiring immediate evacuation, automated dispatch of emergency services, and strobe alarm sirens (e.g. structural fire, chemical rupture, panic stampede).

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph SENSORS ["Multi-Sensor & Camera Telemetry"]
        S1["🌡️ Temperature (°C)"]
        S2["💨 Smoke Density (ppm)"]
        S3["⚠️ Toxic CO / Gas (ppm)"]
        S4["🔊 Sound / Noise (dB)"]
        S5["👥 Motion / Crowd Density (%)"]
        S6["📹 Optical CV Anomaly (0-1.0)"]
    end

    subgraph PREPROCESSING ["Feature Pipeline"]
        VEC["Telemetry Vector x ∈ ℝ⁶"]
        SCALER["StandardScaler\nz = (x - μ) / σ"]
    end

    subgraph CLASSIFIER ["Multinomial Logistic Regression"]
        MODEL["Softmax Hypothesis\nP(Y = k | x) = exp(wₖᵀz + bₖ) / ∑ exp(wⱼᵀz + bⱼ)"]
        PRED["Class 0: Safe\nClass 1: Normal Alert\nClass 2: Emergency"]
    end

    subgraph ENGINE ["Emergency Decision & Auto-Clear Engine"]
        FSM{"State Transition\n& Hysteresis"}
        BUFFER["3 Consecutive Safe Cycles Buffer"]
        GEN_ALERT["🚨 Automatic Alert Dispatcher\n(ID, Snapshot, SOP)"]
        AUTO_CLEAR["✅ Automatic CLEAR Event\n(Duration, CSV Audit Log)"]
    end

    subgraph UI ["Interactive Live Dashboards"]
        WEB["🌐 Modern Web Dashboard (Port 8000)\n- Real-Time Live Status Hero\n- Multi-Sensor Dynamic Gauges\n- Chart.js Telemetry Timeline\n- Manual Sliders & Scenario Drills"]
        CLI["💻 Rich Terminal Console Monitor"]
        CSV["📄 Persistent Alert Audit Trail (CSV)"]
    end

    S1 & S2 & S3 & S4 & S5 & S6 --> VEC
    VEC --> SCALER
    SCALER --> MODEL
    MODEL --> PRED
    PRED --> FSM
    FSM -->|Anomaly Detected| GEN_ALERT
    FSM -->|Safe Detected| BUFFER
    BUFFER -->|3 Verified Safe Cycles| AUTO_CLEAR
    GEN_ALERT --> WEB & CLI & CSV
    AUTO_CLEAR --> WEB & CLI & CSV
```

---

## 📐 Mathematical Formulation of Multiclass Logistic Regression

In multiclass classification with $K = 3$ discrete classes ($\mathcal{Y} \in \{0, 1, 2\}$), the **Multinomial Logistic Regression** model (Softmax Regression) models the posterior probability of each class given normalized feature vector $\mathbf{x} \in \mathbb{R}^D$:

$$P(Y = k \mid \mathbf{x}) = \frac{e^{\mathbf{w}_k^T \mathbf{x} + b_k}}{\sum_{j=0}^{K-1} e^{\mathbf{w}_j^T \mathbf{x} + b_j}}$$

Where:
- $\mathbf{w}_k \in \mathbb{R}^6$ is the learned weight vector for class $k$.
- $b_k \in \mathbb{R}$ is the learned scalar intercept (bias) for class $k$.
- The denominator normalizes the exponential affine transformations such that $\sum_{k=0}^{K-1} P(Y = k \mid \mathbf{x}) = 1$.

### Decision Rule
The predicted class $\hat{y}$ is selected via maximum a posteriori (MAP) estimation:

$$\hat{y} = \arg\max_{k \in \{0, 1, 2\}} P(Y = k \mid \mathbf{x})$$

### Optimization Objective: Categorical Cross-Entropy Loss
Given $N$ training observations with one-hot encoded targets $y_{ik} \in \{0, 1\}$, the model parameters $\mathbf{W} = \{\mathbf{w}_0, \mathbf{w}_1, \mathbf{w}_2\}$ and $\mathbf{b} = \{b_0, b_1, b_2\}$ are estimated by minimizing the cross-entropy log-loss with $L_2$ Tikhonov regularization:

$$\mathcal{L}(\mathbf{W}, \mathbf{b}) = -\frac{1}{N} \sum_{i=1}^N \sum_{k=0}^{K-1} y_{ik} \ln P(Y = k \mid \mathbf{x}_i) + \frac{1}{2C} \sum_{k=0}^{K-1} \|\mathbf{w}_k\|_2^2$$

The optimization is solved iteratively using the **L-BFGS (Limited-memory Broyden–Fletcher–Goldfarb–Shanno)** quasi-Newton algorithm.

---

## 📊 Physical Telemetry Feature Specification

| Feature Identifier | Physical Dimension | Normal Baseline (Class 0) | Normal Alert Threshold (Class 1) | High-Priority Emergency (Class 2) | Typical Incident Trigger |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `temperature_c` | Ambient Thermal (°C) | 18.0 – 26.0 °C | 30.0 – 45.0 °C | > 50.0 °C | Structural fire, heater blowout |
| `smoke_density_ppm` | Particulate Smoke (ppm) | 0.0 – 15.0 ppm | 20.0 – 55.0 ppm | > 60.0 ppm | Cooking flare-up, electrical burn |
| `gas_co_level_ppm` | Carbon Monoxide / Gas (ppm)| 0.0 – 8.0 ppm | 10.0 – 35.0 ppm | > 45.0 ppm | Chemistry lab spill, exhaust leak |
| `sound_noise_db` | Acoustic Pressure (dB) | 40.0 – 72.0 dB | 75.0 – 90.0 dB | > 92.0 dB | Screams, explosion, fire sirens |
| `motion_crowd_density_pct` | Space Occupancy (%) | 10.0 – 55.0 % | 60.0 – 80.0 % | > 85.0 % | Stampede, exit bottleneck |
| `optical_anomaly_score` | Vision Anomaly Index (0–1.0)| 0.00 – 0.28 | 0.35 – 0.65 | > 0.70 | Physical fight, weapon detected |

---

## 🔄 Finite State Machine & Automatic CLEAR Hysteresis

To prevent dangerous rapid alert oscillation (sensor "flapping") caused by sensor noise, the system employs **asymmetric temporal hysteresis**:
- **Alert Activation (Safe $\rightarrow$ Alert/Emergency)**: **Instantaneous (1 cycle)** to guarantee zero latency in student life safety.
- **Alert Clearing (Alert/Emergency $\rightarrow$ Safe)**: Requires **$M = 3$ consecutive nominal cycles** before declaring an `AUTOMATIC_CLEAR` and standing down personnel.

```mermaid
stateDiagram-v2
    [*] --> STATE_SAFE: System Startup
    
    STATE_SAFE --> STATE_NORMAL_ALERT: Sensor Spike (P(Alert) > 0.5)
    STATE_SAFE --> STATE_EMERGENCY: Critical Spike (P(Emerg) > 0.5)
    
    STATE_NORMAL_ALERT --> STATE_EMERGENCY: Escalation (P(Emerg) > 0.5)
    
    STATE_EMERGENCY --> VERIFYING_CLEAR: Sensor drops to Safe (1/3)
    STATE_NORMAL_ALERT --> VERIFYING_CLEAR: Sensor drops to Safe (1/3)
    
    VERIFYING_CLEAR --> STATE_EMERGENCY: Anomaly Re-emerges
    VERIFYING_CLEAR --> STATE_NORMAL_ALERT: Minor Anomaly Re-emerges
    VERIFYING_CLEAR --> VERIFYING_CLEAR_2: Safe Cycle 2/3
    VERIFYING_CLEAR_2 --> AUTOMATIC_CLEAR: Safe Cycle 3/3
    
    AUTOMATIC_CLEAR --> STATE_SAFE: Log CSV Audit Trail & Reset
```

---

## 📈 Model Performance & Evaluation

The trained pipeline was evaluated on a held-out stratified test set of 1,200 samples:

| Metric | Score | Remarks |
| :--- | :--- | :--- |
| **5-Fold Cross-Validation Accuracy** | **99.53% ± 0.32%** | High stability across cross-validation splits |
| **Test Accuracy** | **99.58%** | 1,195 / 1,200 correctly classified |
| **Balanced Accuracy** | **99.70%** | Robust across class imbalances |
| **Log Loss (Cross-Entropy)** | **0.0189** | High prediction certainty / calibrated probabilities |
| **Emergency Recall (Class 2)** | **100.0%** | Zero false negatives for high-priority emergencies |

### Confusion Matrix
```
Predicted ──>    Safe (0)    Normal Alert (1)    Emergency (2)
Actual
Safe (0)           716               4                 0
Normal Alert (1)     1             299                 0
Emergency (2)        0               0               180
```
> [!IMPORTANT]
> Note that for **Class 2 (High-Priority Emergency)**, recall is **100.0%** with zero emergency conditions misclassified as safe. In life-safety engineering, eliminating False Negatives for emergencies is paramount.

---

## 🚀 Quickstart Guide

### 1. Requirements & Setup
Make sure Python 3.10+ is installed. Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Train Model & Generate Diagnostics
```bash
python model_trainer.py
```
This trains the model, saves the pipeline to `models/safety_logistic_model.joblib`, and outputs the confusion matrix and coefficient importance plots.

### 3. Run the Interactive Web Dashboard
```bash
python app.py --port 8000
```
Open **`http://localhost:8000`** in any web browser to access:
- **Glowing Hero Status Banner** with real-time class indicators.
- **Auto-Clear Hysteresis Segment Tracker** (1/3, 2/3, 3/3 verified).
- **Live Gauge Meters** for all 6 telemetry streams.
- **Dynamic Chart.js Timeline** & Softmax Probability Bar Chart.
- **Incident Drill Selector**:
  - `🧪 Science Lab Gas Leak`: Demonstrates Safe $\rightarrow$ Warning $\rightarrow$ Escalated Emergency $\rightarrow$ Ventilation $\rightarrow$ Auto-Clear.
  - `🥪 Cafeteria Smoke Flare-up`: Demonstrates Safe $\rightarrow$ Normal Alert $\rightarrow$ Kitchen window opened $\rightarrow$ Auto-Clear.
  - `🚨 Structural Fire Alarm`: Demonstrates instantaneous High-Priority Emergency dispatch.
  - `🏫 Peaceful Campus Day`: Demonstrates smooth continuous baseline monitoring.
- **Interactive Manual Override Sliders**: Drag raw physical sensor values to test what-if scenarios in real time!
- **Alert History Table & CSV Exporter**: Live log tracking start time, resolution time, and incident duration.

### 4. Run CLI Monitor in Terminal
For terminal demonstrations or automated testing:
```bash
python cli_monitor.py --scenario chemical_leak --interval 0.8
```

---

## 📂 Project Repository Structure

```
school_safety_emergency_system/
├── app.py                      # REST API & Web Dashboard Server
├── cli_monitor.py              # Rich terminal CLI monitor & drill runner
├── emergency_engine.py         # State machine, alert dispatcher & auto-clear engine
├── data_generator.py           # Synthetic physical multi-sensor dataset generator
├── model_trainer.py            # Logistic Regression training & evaluation pipeline
├── requirements.txt            # Python dependencies
├── README.md                   # Academic project documentation
├── static/
│   └── index.html              # Responsive dark-theme dashboard (Glassmorphism & Chart.js)
├── data/
│   └── school_safety_dataset.csv # Generated dataset (6,000 samples)
├── models/
│   ├── safety_logistic_model.joblib # Serialized scikit-learn pipeline
│   ├── model_metadata.json          # Metrics, scaler parameters & feature weights
│   ├── confusion_matrix.png         # Confusion matrix evaluation plot
│   └── feature_coefficients.png     # Feature importance / log-odds bar chart
└── logs/
    └── alert_history.csv       # Persistent audit log of triggered and cleared incidents
```

---

## 🛡️ Academic & Ethical Considerations

> [!CAUTION]
> **Real-World Deployment Disclaimer**:
> This software is an academic demonstration and architectural prototype. A production life-safety emergency system requires:
> 1. **Hardware Certification**: Sensors must meet regulatory standards such as **UL 217 / UL 268** (Smoke), **UL 2034** (CO), and **NFPA 72** (National Fire Alarm and Signaling Code).
> 2. **Communications Fault Tolerance**: Hardware sensor arrays must utilize redundant mesh protocols (LoRaWAN, Zigbee PRO, dual SIM LTE-M/NB-IoT) with power backups (UPS battery modules).
> 3. **Human-in-the-Loop Safeguards**: While Normal Alerts can be dispatched automatically to campus marshals, automated municipal fire/police dispatch must follow localized E-911 and PSAP confirmation protocols.
