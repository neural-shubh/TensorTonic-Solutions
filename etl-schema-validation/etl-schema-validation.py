def validate_records(records, schema):
    results = []

    for i, record in enumerate(records):
        errors = []

        for field in schema:
            col = field["column"]
            expected = field["type"]
            nullable = field["nullable"]

            if col not in record:
                errors.append(f"{col}: missing")
                continue

            value = record[col]

            if value is None:
                if not nullable:
                    errors.append(f"{col}: null")
                continue

            if expected == "int":
                valid_type = type(value) == int
            elif expected == "float":
                valid_type = type(value) in (int, float)
            else:
                valid_type = type(value) == str

            if not valid_type:
                errors.append(
                    f"{col}: expected {expected}, got {type(value).__name__}"
                )
                continue

            if expected in ("int", "float"):
                if "min" in field and value < field["min"]:
                    errors.append(f"{col}: out of range")
                    continue

                if "max" in field and value > field["max"]:
                    errors.append(f"{col}: out of range")

        results.append({
            "record_index": i,
            "is_valid": len(errors) == 0,
            "errors": errors
        })

    return results
