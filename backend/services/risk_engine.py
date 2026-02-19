def compute_national_risk(score):
    if score == 2:
        return "CRITICAL"
    elif score == 1:
        return "ELEVATED"
    return "STABLE"
