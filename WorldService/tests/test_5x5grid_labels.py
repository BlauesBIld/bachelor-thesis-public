# app.py (snippets to add)
from data.datasets import load_dataset
from world.grid_assign import assign_5x5_concepts

terms = load_dataset(target_size=15000, min_zipf=3.8)

plan = assign_5x5_concepts(
    "banana",
    "wheel",
    "can",
    "coral",
    dataset_terms=terms,
)

print(plan.strings)
