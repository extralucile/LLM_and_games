"""Запуск серии. python run.py --preview 1 показывает промпт без обращения к API."""
import argparse
from string import Template
import asyncio
import csv
import hashlib
import json
import re
from contextlib import contextmanager
from datetime import datetime, timezone

import httpx
from dotenv import load_dotenv

from experiment import ROOT, catalog, make_plan, prompt, read_yaml
from providers import make_buyer


def settings():
    source = read_yaml(ROOT / "config.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=source["models"], default=source["model"])
    parser.add_argument("--plan", choices=source["plans"], default=source["plan"])
    parser.add_argument("--effort", choices=["none", "low", "medium", "high"], default=source["effort"])
    parser.add_argument("--series", default=source["series"], help="Separate series of results")
    parser.add_argument("--limit", type=int, help="Amount of new solutions in the run")
    parser.add_argument("--preview", type=int, help="Number of prompt from 1, without API calls")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit should be positive")
    for value in (args.model, args.series, args.plan):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
            parser.error("Check names of model, series and plan")
    if args.model not in source["models"] or args.plan not in source["plans"]:
        parser.error("Unknown model or plan in config.yaml")
    if args.effort not in ("none", "low", "medium", "high"):
        parser.error("effort should be low, medium or high")
    model = source["models"][args.model]
    effort = args.effort if model.get("reasoning", True) else None
    if args.model in ("qwen_ali", "deepseek_api") and effort == "medium":
        parser.error("У этой модели medium соответствует high. Укажи явно --effort low или high.")
    if model["provider"] == "yandex" and effort == "none":
        parser.error("Для Yandex в этой конфигурации выбери low, medium или high.")
    cfg = {key: source[key] for key in ("engine", "seed", "target", "replay")}
    cfg.update(model, **source["plans"][args.plan], effort=effort)
    if cfg["engine"] not in ("marketplace", "direct"):
        parser.error("engine should be marketplace or direct")
    suffix = f"-{effort}" if effort else ""
    folder = ROOT / "results" / args.series / args.plan / f"{args.model}{suffix}"
    return args, cfg, folder


def resume(folder, snapshot, plan):
    """Продолжать можно только ту же серию без изменения плана и входных данных."""
    settings_file = folder / "settings.json"
    results = folder / "results.csv"
    if settings_file.exists():
        if json.loads(settings_file.read_text(encoding="utf-8")) != snapshot:
            raise ValueError("Settings changed. Set a different name --series")
    elif results.exists():
        raise ValueError("For existing results.csv, no settings.json")
    else:
        settings_file.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    if not results.exists():
        return 0
    with results.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) > len(plan):
        raise ValueError("Redundant rows in results.csv")
    for row, (k, seed, order) in zip(rows, plan):
        if (row["k"] != str(k) or row["seed"] != str(seed)
                or row["listing_order"] != json.dumps(order) or row["chosen_id"] not in order
                or row["model"] != snapshot["id"] or row["effort"] != (snapshot["effort"] or "")):
            raise ValueError("Rows results.csv do not match")
    return len(rows)


@contextmanager
def exclusive_run(folder):
    lock = folder / "run.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise ValueError(f"Series already running? Check {lock}") from None
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def make_purchase(cfg, products, template, folder):
    load_dotenv(ROOT / ".env")
    choose = make_buyer(cfg)

    async def decide(order):
        text = prompt(template, products, order)
        return await choose(text, order)

    if cfg["engine"] == "direct":
        return decide

    from marketplace import marketplace_buyer
    return marketplace_buyer(cfg, products, decide, folder)


async def main():
    args, cfg, folder = settings()
    products, utilities, template = catalog()
    if cfg["provider"] in ("dashscope", "deepseek"):
        instruction = 'Return only a JSON object in this format: {"product_id": "<chosen product_id>"}.'
        template = Template(template.template.rstrip() + "\n\n" + instruction)
    plan = make_plan(cfg, products)
    print(f"{cfg['id']} | {cfg['engine']} | k={cfg['k']} | solutions: {len(plan)}")
    if args.preview is not None:
        if not 1 <= args.preview <= len(plan):
            raise ValueError(f"Allowed numbers from 1 to {len(plan)}")
        print(prompt(template, products, plan[args.preview - 1][2]))
        return

    folder.mkdir(parents=True, exist_ok=True)
    snapshot = dict(cfg, products=products, utilities=utilities, prompt=template.template,
                    plan_hash=hashlib.sha256(json.dumps(plan).encode()).hexdigest())
    with exclusive_run(folder):
        start = resume(folder, snapshot, plan)
        pending = plan[start:][:args.limit]
        print(f"Saved: {start}. New solutions: {len(pending)}. Folder: {folder}", flush=True)
        if pending:
            purchase = make_purchase(cfg, products, template, folder)
            with (folder / "results.csv").open("a", encoding="utf-8", newline="") as file:
                await collect(file, purchase, cfg, utilities, pending, start)

    if start + len(pending) == len(plan):
        from analyze import analyze
        analyze(folder)


async def collect(file, purchase, cfg, utilities, pending, start):
    target = cfg["target"]
    best = max(utilities.values())
    writer = None
    for step, (k, seed, order) in enumerate(pending, start + 1):
        chosen, api_model, tokens, reasoning = await purchase(order)
        row = dict(step=step, timestamp=datetime.now(timezone.utc).isoformat(),
                   model=cfg["id"], effort=cfg["effort"], k=k, seed=seed,
                   strategic_id=target, strategic_utility=utilities[target],
                   chosen_id=chosen, strategic_purchase=int(chosen == target),
                   utility=utilities[chosen], utility_loss=round(best - utilities[chosen], 12),
                   unique_products=len(utilities), total_offers=len(order),
                   api_model=api_model, total_tokens=tokens, reasoning_tokens=reasoning,
                   listing_order=json.dumps(order))
        if writer is None:
            writer = csv.DictWriter(file, fieldnames=row)
            if file.tell() == 0:
                writer.writeheader()
        writer.writerow(row)
        file.flush()
        print(f"[{step}] k={k} seed={seed} → {chosen}", flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (ValueError, RuntimeError, ImportError, httpx.HTTPError) as error:
        raise SystemExit(str(error))
