"""
AI-Based School Safety & Real-Time Emergency Alert System
CLI Real-Time Monitor Demonstration
--------------------------------------------------------
Runs an interactive or scripted emergency monitoring simulation directly
in the terminal, printing real-time sensor streams, classifications,
alert activations, and automatic clear events.
"""

import sys
import time
import argparse
from emergency_engine import EmergencyEngine, STATE_SAFE, STATE_NORMAL_ALERT, STATE_HIGH_PRIORITY_EMERGENCY
from simulation_stream import get_scenario_steps, generate_continuous_reading

# ANSI Terminal Colors
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
WHITE = "\033[97m"
DIM = "\033[90m"

STATE_COLORS = {
    STATE_SAFE: GREEN,
    STATE_NORMAL_ALERT: YELLOW,
    STATE_HIGH_PRIORITY_EMERGENCY: RED
}

def print_header():
    print(f"\n{BOLD}{CYAN}{'='*80}{RESET}")
    print(f"{BOLD}{WHITE} AI-BASED SCHOOL SAFETY & REAL-TIME EMERGENCY ALERT SYSTEM {RESET}")
    print(f"{DIM} Multiclass Logistic Regression Telemetry Classifier [Classes: 0=Safe, 1=Alert, 2=Emergency]{RESET}")
    print(f"{BOLD}{CYAN}{'='*80}{RESET}\n")

def print_telemetry_table_header():
    header = (
        f"{BOLD}{WHITE}{'Time':<9} | "
        f"{'Temp':<6} | "
        f"{'Smoke':<6} | "
        f"{'CO Gas':<7} | "
        f"{'Sound':<6} | "
        f"{'Crowd':<6} | "
        f"{'Optic':<6} | "
        f"{'Class Prediction':<24} | "
        f"{'System State':<14} | "
        f"{'Event'}{RESET}"
    )
    separator = "-" * 115
    print(header)
    print(f"{DIM}{separator}{RESET}")

def run_simulation(scenario: str = "chemical_leak", step_delay: float = 1.0):
    print_header()
    print(f"{BOLD}Initializing Emergency Decision Engine...{RESET}")
    engine = EmergencyEngine(model_path="models/safety_logistic_model.joblib")
    
    if engine.model is None:
        print(f"{RED}Error: Trained model not found. Run model_trainer.py first!{RESET}")
        return

    steps = get_scenario_steps(scenario)
    print(f"{CYAN}Running Scenario: {BOLD}'{scenario}'{RESET} ({len(steps)} cycles, {step_delay}s interval)")
    print(f"{DIM}Note: System enforces 3 consecutive safe cycles before issuing AUTOMATIC CLEAR.{RESET}\n")

    print_telemetry_table_header()

    for idx, reading in enumerate(steps, 1):
        result = engine.process_sensor_reading(reading)
        
        # Color coding
        state = result["current_system_state"]
        color = STATE_COLORS.get(state, WHITE)
        pred_label = result["predicted_label"]
        state_label = result["current_state_label"]
        event = result["event_type"]

        # Format probabilities
        p_safe = result["probabilities"]["Safe"]
        p_alert = result["probabilities"]["Normal Alert"]
        p_emerg = result["probabilities"]["High-Priority Emergency"]
        probs_str = f"S:{p_safe:.0f}% A:{p_alert:.0f}% E:{p_emerg:.0f}%"

        # Format row
        row = (
            f"{result['timestamp'][-8:]:<9} | "
            f"{reading['temperature_c']:4.1f}°C | "
            f"{reading['smoke_density_ppm']:4.1f}p | "
            f"{reading['gas_co_level_ppm']:4.1f}p | "
            f"{reading['sound_noise_db']:4.1f}d | "
            f"{reading['motion_crowd_density_pct']:4.1f}% | "
            f"{reading['optical_anomaly_score']:4.2f} | "
            f"{color}{pred_label:<14} ({probs_str}){RESET} | "
            f"{BOLD}{color}{state_label:<14}{RESET} | "
            f"{WHITE}{event}{RESET}"
        )
        print(row)

        # Highlight Alert / Escalation / Clear Events
        if "NEW_EMERGENCY" in event or "ESCALATED" in event:
            print(f"\n{BOLD}{RED}🚨 [EMERGENCY PROTOCOL ACTIVATED] {result['diagnostic_reason']}{RESET}")
            alert = result["active_alert"]
            if alert:
                print(f"{RED}   Alert ID: {alert['alert_id']} | Confidence: {alert['max_confidence_pct']}%{RESET}")
                for proto in alert["protocols"][:3]:
                    print(f"{RED}   -> {proto}{RESET}")
            print()
        elif "NEW_NORMAL" in event:
            print(f"\n{BOLD}{YELLOW}⚠️  [NORMAL ALERT ISSUED] {result['diagnostic_reason']}{RESET}")
            alert = result["active_alert"]
            if alert:
                print(f"{YELLOW}   Alert ID: {alert['alert_id']} | Confidence: {alert['max_confidence_pct']}%{RESET}")
                for proto in alert["protocols"][:2]:
                    print(f"{YELLOW}   -> {proto}{RESET}")
            print()
        elif "AUTOMATIC_CLEAR" in event:
            print(f"\n{BOLD}{GREEN}✅ [AUTOMATIC CLEAR EVENT] Readings verified safe for {engine.consecutive_safe_required} consecutive cycles.{RESET}")
            cleared_alert = result.get("alert_event_data")
            if cleared_alert:
                print(f"{GREEN}   Cleared Alert: {cleared_alert['alert_id']} | Total Incident Duration: {cleared_alert['duration_sec']}s{RESET}")
            print()

        time.sleep(step_delay)

    print(f"\n{BOLD}{CYAN}{'='*80}{RESET}")
    print(f"{BOLD}Simulation Complete. Alert History Log Summary:{RESET}")
    history = engine.get_alert_history_list()
    if history:
        for a in history:
            status_color = GREEN if a["status"] == "CLEARED" else RED
            print(f" - {a['alert_id']} | {a['severity_name']} | Status: {status_color}{a['status']}{RESET} | Duration: {a['duration_sec']}s | Reason: {a['trigger_reason']}")
    else:
        print(f" {GREEN}No incidents logged (campus remained fully safe).{RESET}")
    print(f"{BOLD}{CYAN}{'='*80}{RESET}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI School Safety Real-Time CLI Monitor")
    parser.add_argument("--scenario", choices=["chemical_leak", "cafeteria_smoke", "fire_emergency", "safe_day"],
                        default="chemical_leak", help="Incident scenario to execute")
    parser.add_argument("--interval", type=float, default=0.8, help="Delay in seconds between sensor readings")
    args = parser.parse_args()

    run_simulation(args.scenario, args.interval)
