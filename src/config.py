import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
EPINIONS_PATH = os.path.join(BASE_DIR, "dataset", "soc-Epinions1.txt.gz")

os.makedirs(RESULTS_DIR, exist_ok=True)