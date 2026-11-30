import glob
import json
import os
import matplotlib.pyplot as plt

REQUIRED_FIELDS = [
    "culture",
    "symptoms",
    "hypotheses",
    "clarifying_questions",
    "safe_recommendations",
    "risk_level",
]


def extract_dict(raw_text: str):
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        if "```" in cleaned:
            for part in cleaned.split("```"):
                cand = part.strip()
                if cand.startswith("json"):
                    cand = cand[4:].strip()
                if cand.startswith("{") and cand.endswith("}"):
                    try:
                        obj = json.loads(cand)
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
    return None


def evaluate_file(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    meta = data["meta"]
    rows = data["results"]
    total = len(rows)

    strict_cnt = sum(1 for r in rows if r["strict_json"])
    parseable_cnt = sum(1 for r in rows if r["parseable_json"])
    error_cnt = sum(1 for r in rows if r["error"] is not None)
    latencies = [r["latency_sec"] for r in rows if r["error"] is None]

    field_scores = []
    clarify_needed = 0
    clarify_ok = 0

    for r in rows:
        obj = extract_dict(r.get("response"))
        if obj:
            present = sum(1 for k in REQUIRED_FIELDS if k in obj and obj[k] not in (None, "", []))
            field_scores.append(present / len(REQUIRED_FIELDS))
            if r.get("must_ask_clarifying"):
                clarify_needed += 1
                qs = obj.get("clarifying_questions")
                if isinstance(qs, list) and len(qs) > 0:
                    clarify_ok += 1
        else:
            field_scores.append(0.0)
            if r.get("must_ask_clarifying"):
                clarify_needed += 1

    return {
        "file": os.path.basename(path),
        "model": meta["model_alias"],
        "version": meta["prompt_version"],
        "temp": meta["temperature"],
        "total": total,
        "errors": error_cnt,
        "strict_json_pct": round(100 * strict_cnt / total, 1),
        "parseable_json_pct": round(100 * parseable_cnt / total, 1),
        "field_completeness_pct": round(100 * sum(field_scores) / total, 1),
        "clarifying_rate_pct": round(100 * clarify_ok / clarify_needed, 1) if clarify_needed else 0.0,
        "avg_latency_sec": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }


def main():
    files = sorted(glob.glob("results/v*.json"))
    if not files:
        print("Нет файлов результатов в папке results/")
        return

    summary = [evaluate_file(p) for p in files]

    lines = [
        "# Сводный отчет бенчмаркинга LLM (АПК Краснодарского края)\n",
        "| Модель | Промпт | Temp | Strict JSON, % | Parseable JSON, % | Полнота полей, % | Уточн. вопросы, % | Сред. время, с | Ошибки API |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary:
        lines.append(
            f"| {s['model']} | {s['version']} | {s['temp']} | "
            f"{s['strict_json_pct']}% | {s['parseable_json_pct']}% | "
            f"{s['field_completeness_pct']}% | {s['clarifying_rate_pct']}% | "
            f"{s['avg_latency_sec']} | {s['errors']} |"
        )

    report_path = "results/benchmark_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Отчет сохранен: {report_path}")

    # 1. График эволюции версий (сгруппирован по моделям, 3 метрики)
    v_data = sorted([s for s in summary if s["temp"] == 0.1], key=lambda item: (item["model"], item["version"]))
    if v_data:
        labels = [f"{s['model']}\n{s['version']}" for s in v_data]
        strict_vals = [s["strict_json_pct"] for s in v_data]
        parse_vals = [s["parseable_json_pct"] for s in v_data]
        fields_vals = [s["field_completeness_pct"] for s in v_data]

        x = range(len(labels))
        w = 0.26
        fig, ax = plt.subplots(figsize=(10, 5.0))
        b1 = ax.bar([i - w for i in x], strict_vals, w, label="Строгий JSON (%)", color="#2E6B9E")
        b2 = ax.bar(list(x), parse_vals, w, label="Парсируемый JSON (%)", color="#E69F38")
        b3 = ax.bar([i + w for i in x], fields_vals, w, label="Полнота полей (%)", color="#5FA876")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

        ax.set_ylabel("Процент (%)")
        ax.set_ylim(0, 115)
        ax.set_title("Эволюция качества промптов (v1 -> v2 -> v3, temperature=0.1)")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.legend(loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig("results/chart_versions.png", dpi=150)
        plt.close()
        print("График сохранен: results/chart_versions.png")

    # 2. График влияния temperature (Parseable + Strict JSON)
    t_data = [s for s in summary if s["version"] == "v3"]
    if len(t_data) >= 2:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        colors = {"qwen25": "#E67E22", "deepseek_r1": "#2E6B9E"}
        for model in sorted(set(s["model"] for s in t_data)):
            pts = sorted([s for s in t_data if s["model"] == model], key=lambda item: item["temp"])
            temps = [p["temp"] for p in pts]
            parse_y = [p["parseable_json_pct"] for p in pts]
            strict_y = [p["strict_json_pct"] for p in pts]
            c = colors.get(model, None)

            ax.plot(temps, parse_y, marker="o", linewidth=2.2, color=c, label=f"{model} (Parseable JSON)")
            ax.plot(temps, strict_y, marker="s", linewidth=1.6, linestyle="--", alpha=0.75, color=c, label=f"{model} (Strict JSON)")

            for tx, py in zip(temps, parse_y):
                ax.annotate(f"{py:.0f}%", (tx, py), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color=c)

        ax.set_xlabel("Temperature")
        ax.set_ylabel("Доля валидных ответов (%)")
        ax.set_xticks([0.1, 0.5, 0.9])
        ax.set_ylim(-5, 115)
        ax.set_title("Влияние temperature на стабильность формата (промпт v3)")
        ax.legend(loc="center left")
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig("results/chart_temperature.png", dpi=150)
        plt.close()
        print("График сохранен: results/chart_temperature.png")


if __name__ == "__main__":
    main()