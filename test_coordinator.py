from coordinator_agent.agent import generate_vocalhealth_report

report = generate_vocalhealth_report(
    pitch_results="Pitch analysis results will appear here.",
    voice_quality_results="Voice quality results will appear here.",
    speech_results="Speech analysis results will appear here.",
    breathing_results="Low-energy intervals only; breathing rate unavailable.",
    coaching_results="General speaking practice recommendations.",
    safety_results="No diagnosis. Measurements require appropriate validation."
)

print("\n========== VOCALHEALTH AI REPORT ==========\n")

for section, result in report["sections"].items():
    print(f"\n{section.upper()}")
    print(result)

print("\nIMPORTANT:")
print(report["important_disclaimer"])