from diagnosis.engine import diagnose_trace


trace_id = "cc5239ff-65b5-45fc-866b-a412889152f4"

result = diagnose_trace(trace_id)

print("\n========== DIAGNOSTIC RESULT ==========")

print("Trace ID:", result["trace_id"])
print("Root cause:", result["root_cause"])
print("Anomaly:", result["anomaly"])
print("Status:", result["status"])

print("=======================================")