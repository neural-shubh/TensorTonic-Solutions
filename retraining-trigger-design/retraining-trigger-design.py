def retraining_policy(daily_stats, config):
    budget = config["budget"]
    cooldown = config["cooldown"]
    cost = config["retrain_cost"]

    last_retrain_day = -cooldown
    days_since_retrain = 0
    result = []

    for stats in daily_stats:
        day = stats["day"]
        days_since_retrain += 1

        triggered = (
            stats["drift_score"] > config["drift_threshold"]
            or stats["performance"] < config["performance_threshold"]
            or days_since_retrain >= config["max_staleness"]
        )

        cooldown_ok = day - last_retrain_day >= cooldown
        budget_ok = budget >= cost

        if triggered and cooldown_ok and budget_ok:
            result.append(day)
            budget -= cost
            last_retrain_day = day
            days_since_retrain = 0

    return result
