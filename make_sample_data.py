import os

import pandas as pd
import random

random.seed(42)
# (department, headcount, base attrition chance); Legal has 3 staff (low sample), HR never loses anyone
depts = [("Sales", 60, 0.30), ("IT", 50, 0.18), ("Finance", 30, 0.10),
         ("Operations", 40, 0.22), ("HR", 12, 0.0), ("Legal", 3, 0.33)]
rows, i = [], 1
for d, n, p in depts:
    for _ in range(n):
        ot = random.choice(["Yes", "No"])
        sat = random.choice([1, 2, 3, 4])
        chance = 0.0 if p == 0 else min(0.9, p + (0.15 if ot == "Yes" else 0) + (0.1 if sat <= 2 else -0.05))
        rows.append({"emp_id": f"E{i:04d}", "department": d,
                     "years_at_company": random.randint(0, 15),
                     "monthly_income": random.randint(25000, 150000),
                     "overtime": ot, "job_satisfaction": sat,
                     "attrition": "Yes" if random.random() < chance else "No"})
        i += 1
os.makedirs("data", exist_ok=True)
pd.DataFrame(rows).to_csv("data/employee_attrition.csv", index=False)
