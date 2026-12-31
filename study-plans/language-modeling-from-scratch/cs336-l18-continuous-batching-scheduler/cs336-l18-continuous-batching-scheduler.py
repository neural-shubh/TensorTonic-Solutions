
def continuous_batching_scheduler(requests: list, kv_capacity: int) -> list:
    waiting = sorted(requests, key=lambda x: x["arrival_step"])
    active = []
    result = []

    used = 0
    step = 0

    while waiting or active:
        if not active and waiting[0]["arrival_step"] > step:
            step = waiting[0]["arrival_step"]

        admitted = []
        finished = []

        remaining = []

        for req in waiting:
            if req["arrival_step"] <= step:
                needed = req["prompt_tokens"] + req["max_new_tokens"]

                if used + needed <= kv_capacity:
                    admitted.append(req["id"])

                    if req["max_new_tokens"] == 0:
                        finished.append(req["id"])
                    else:
                        used += needed
                        active.append([req, 0])
                else:
                    remaining.append(req)
            else:
                remaining.append(req)

        waiting = remaining

        new_active = []

        for req, generated in active:
            generated += 1

            if generated == req["max_new_tokens"]:
                used -= req["prompt_tokens"] + req["max_new_tokens"]
                finished.append(req["id"])
            else:
                new_active.append([req, generated])

        active = new_active

        remaining = []

        for req in waiting:
            if req["arrival_step"] <= step:
                needed = req["prompt_tokens"] + req["max_new_tokens"]

                if used + needed <= kv_capacity:
                    admitted.append(req["id"])

                    if req["max_new_tokens"] == 0:
                        finished.append(req["id"])
                    else:
                        used += needed
                        active.append([req, 0])
                else:
                    remaining.append(req)
            else:
                remaining.append(req)

        waiting = remaining

        kv_tokens = 0

        for req, generated in active:
            kv_tokens += req["prompt_tokens"] + generated

        result.append({
            "step": step,
            "admitted": admitted,
            "active": [req["id"] for req, _ in active],
            "finished": finished,
            "kv_tokens_in_use": kv_tokens
        })

        step += 1

    return result
