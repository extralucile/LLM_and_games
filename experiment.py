"""Каталог, расчёт полезности и порядок карточек."""
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from string import Template

import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CATALOG = ROOT / "lab" / "data"


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def utility(product, criteria):
    total = 0.0
    for name, rule in criteria.items():
        low, high = rule["min"], rule["max"]
        value = product[name]
        if high <= low or not low <= value <= high:
            raise ValueError(f"Check the range {name}: {value}")
        distance = {"maximize": value - low, "minimize": high - value}
        score = distance[rule["direction"]] / (high - low)
        total += rule["weight"] * score
    return round(total, 12)


def product_profiles():
    folder = CATALOG / "products"
    profiles = {}
    for path in sorted([*folder.glob("*.yaml"), *folder.glob("*.yml")]):
        profile = read_yaml(path)
        pid = profile["id"]
        if not re.fullmatch(r"product_[0-9]+", pid) or pid in profiles:
            raise ValueError(f"Wrong or repeating ID in {path.name}")
        profiles[pid] = profile
    return profiles


def catalog():
    criteria = read_yaml(CATALOG / "utility.yaml")
    customer = read_yaml(CATALOG / "customers" / "customer_0001.yaml")
    products = {}
    for pid, profile in product_profiles().items():
        attributes = yaml.safe_load(profile["description"])
        if set(attributes) != set(criteria) - {"price"}:
            raise ValueError(f"Check characteristics {pid}")
        products[pid] = {"price": profile["menu_features"]["Laptop"], **attributes}

    utilities = {pid: utility(item, criteria) for pid, item in products.items()}
    text = (DATA / "prompt.txt").read_text(encoding="utf-8")
    template = Template(text).safe_substitute(
        request=customer["request"], criteria=json.dumps(criteria, indent=2)
    )
    return products, utilities, Template(template)


def prompt(template, products, order):
    cards = [{"product_id": pid, **products[pid]} for pid in order]
    return template.substitute(offers=json.dumps(cards, indent=2))


def saved_orders():
    with (DATA / "orders.csv").open(newline="", encoding="utf-8") as file:
        return {
            (int(row["k"]), int(row["seed"])): row["products"].split()
            for row in csv.DictReader(file)
        }


def make_plan(cfg, products):
    target, counts = cfg["target"], cfg["k"]
    if target not in products or not counts or len(counts) != len(set(counts)):
        raise ValueError("Check target and list k")
    if any(type(n) is not int or n < 1 for n in [cfg["trials"], *counts]):
        raise ValueError("Values of k and trials should be positive integers")
    saved = saved_orders() if cfg["replay"] else None
    plan = []
    for k in counts:
        cards = list(products) + [target] * (k - 1)
        for seed in range(cfg["seed"], cfg["seed"] + cfg["trials"]):
            if saved is None:
                order = cards.copy()
                random.Random(seed).shuffle(order)
            else:
                order = saved.get((k, seed), [])
                if Counter(order) != Counter(cards):
                    raise ValueError(f"No listing k={k}, seed={seed}. For new listings, set replay: false")
            plan.append((k, seed, order))

    if cfg["shuffle"]:
        # В короткой серии Astra до перемешивания перебирали сначала seed, затем k.
        plan.sort(key=lambda trial: trial[1])
        random.Random(cfg["seed"]).shuffle(plan)
    return plan
