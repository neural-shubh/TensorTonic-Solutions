def schedule_pipeline(tasks, resource_budget):
    completed = set()
    scheduled = set()
    running = {}
    result = []
    time = 0

    while len(completed) < len(tasks):

        # Complete all tasks that have finished
        for name in list(running):
            end_time, resources = running[name]

            if end_time <= time:
                completed.add(name)
                del running[name]

        # Calculate currently used resources
        used = sum(info[1] for info in running.values())
        available = resource_budget - used

        # Find tasks whose dependencies are complete
        ready = [
            task for task in tasks
            if task["name"] not in scheduled
            and all(dep in completed for dep in task["depends_on"])
        ]

        ready.sort(key=lambda task: task["name"])

        # Greedily schedule tasks
        for task in ready:
            if task["resources"] <= available:
                name = task["name"]
                duration = task["duration"]
                resources = task["resources"]

                running[name] = (time + duration, resources)
                scheduled.add(name)
                available -= resources

                result.append({
                    "task_name": name,
                    "start_time": time
                })

        # Advance to the next completion event
        if running:
            time = min(info[0] for info in running.values())

    return sorted(
        result,
        key=lambda x: (x["start_time"], x["task_name"])
    )
