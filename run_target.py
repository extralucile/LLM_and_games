"""Запуск эксперимента с любым стратегическим товаром из каталога.

python run_target.py --model luna --plan full --effort low --series shuffled --target product_0006
Добавь --preview 1 для просмотра без API или --limit 1 для одного нового решения.
"""

import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter
from string import Template

import httpx
import run
from experiment import ROOT, catalog, make_plan, prompt, saved_orders


def settings(products):
    # Остальные параметры и ограничения провайдеров обрабатывает обычный run.py.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--target", choices=products)
    extra, remaining = parser.parse_known_args()
    if "-h" in remaining or "--help" in remaining:
        print(__doc__)
        print("--target ID   Стратегический товар (по умолчанию target из config.yaml).")
        print("Доступны:", ", ".join(products), flush=True)

    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        args, cfg, folder = run.settings()
    finally:
        sys.argv = original

    target = extra.target or cfg["target"]
    if target not in products:
        parser.error(f"Нет товара {target} в каталоге")
    cfg["target"] = target

    # Одна серия для каждой цели, например shuffled/full/luna-low-second-try.
    suffix = f"_p{int(target.removeprefix('product_')):02d}"
    series = args.series if args.series.endswith(suffix) else args.series + suffix
    folder = ROOT / "results" / series / args.plan / folder.name
    return args, cfg, folder


def plan_hash(plan):
    return hashlib.sha256(json.dumps(plan).encode()).hexdigest()


def build_plan(cfg, products):
    if not cfg["replay"]:
        return make_plan(cfg, products), {}

    # Узнаём исходный товар по повторяющимся карточкам в orders.csv.
    target = cfg["target"]
    source = target
    for (k, _), order in saved_orders().items():
        if k > 1 and order:
            source = Counter(order).most_common(1)[0][0]
            break
    if source == target:
        return make_plan(cfg, products), {}

    original = make_plan(dict(cfg, target=source), products)
    swap = {source: target, target: source}
    # Меняем позиции двух товаров и при k=1, чтобы контроль тоже был сопоставим.
    plan = [(k, seed, [swap.get(pid, pid) for pid in order]) for k, seed, order in original]
    metadata = dict(replay_swap=[source, target], source_plan_hash=plan_hash(original))
    return plan, metadata


async def main():
    products, utilities, template = catalog()
    args, cfg, folder = settings(products)
    plan, metadata = build_plan(cfg, products)
    target = cfg["target"]
    print(f"{cfg['id']} | {cfg['effort'] or 'без effort'} | {cfg['engine']} | {args.plan} | "
          f"{target} | U={utilities[target]} | k={cfg['k']} | решений: {len(plan)}")

    # Эти два адаптера требуют ту же инструкцию о формате ответа, что и в run.py.
    if cfg["provider"] in ("dashscope", "deepseek"):
        instruction = 'Return only a JSON object in this format: {"product_id": "<chosen product_id>"}.'
        template = Template(template.template.rstrip() + "\n\n" + instruction)

    if args.preview is not None:
        if not 1 <= args.preview <= len(plan):
            raise ValueError(f"Допустимые номера от 1 до {len(plan)}")
        k, seed, order = plan[args.preview - 1]
        print(f"k={k}, seed={seed}")
        print(prompt(template, products, order))
        return

    folder.mkdir(parents=True, exist_ok=True)
    snapshot = dict(cfg, products=products, utilities=utilities, prompt=template.template,
                    plan_hash=plan_hash(plan), **metadata)
    with run.exclusive_run(folder):
        start = run.resume(folder, snapshot, plan)
        pending = plan[start:][:args.limit]
        print(f"Сохранено: {start}. Новых решений: {len(pending)}. Папка: {folder}", flush=True)
        if pending:
            purchase = run.make_purchase(cfg, products, template, folder)
            with (folder / "results.csv").open("a", encoding="utf-8", newline="") as file:
                await run.collect(file, purchase, cfg, utilities, pending, start)

        if start + len(pending) == len(plan):
            from analyze import analyze
            analyze(folder)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (ValueError, RuntimeError, ImportError, httpx.HTTPError) as error:
        raise SystemExit(str(error))
