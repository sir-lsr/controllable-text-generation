"""
实验主控脚本
一键运行完整实验流程：数据准备 -> 模型训练 -> 生成分析 -> 可视化 -> 报告生成
"""

import os
import sys
import time
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_banner(title):
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def step_data_preparation():
    print_banner("Step 1/5  数据准备")
    from data_preparation import build_dataset
    stats = build_dataset()
    return stats


def step_model_training():
    print_banner("Step 2/5  模型训练")
    from model_training import train_model
    history = train_model()
    return history


def step_generation_analysis():
    print_banner("Step 3/5  生成实验与分析")
    from generation_analysis import run_generation_experiments
    results = run_generation_experiments()
    return results


def step_visualization():
    print_banner("Step 4/5  可视化")
    from visualization import generate_all_figures
    fig_dir = generate_all_figures()
    return fig_dir


def step_report_generation():
    print_banner("Step 5/5  生成分析报告")
    from report_generator import generate_full_report
    report_path = generate_full_report()
    return report_path


def main():
    parser = argparse.ArgumentParser(description="可控文本生成实验流程")
    parser.add_argument("--skip-train", action="store_true",
                        help="跳过训练步骤（使用已有模型）")
    parser.add_argument("--only", choices=["data", "train", "gen", "viz", "report"],
                        help="只运行指定步骤")
    args = parser.parse_args()

    total_start = time.time()
    print_banner("可控文本生成与模型行为分析  完整实验流程")
    print(f"  运行模式: {'--skip-train' if args.skip_train else '全流程'}")

    results_log = {}

    try:
        if args.only == "data" or args.only is None:
            t = time.time()
            stats = step_data_preparation()
            results_log["data"] = {"status": "ok", "time": round(time.time()-t, 1), "stats": stats}

        if not args.skip_train and (args.only == "train" or args.only is None):
            t = time.time()
            history = step_model_training()
            results_log["train"] = {
                "status": "ok",
                "time": round(time.time()-t, 1),
                "best_ppl": history.get("best_ppl"),
            }

        if args.only == "gen" or args.only is None:
            t = time.time()
            step_generation_analysis()
            results_log["gen"] = {"status": "ok", "time": round(time.time()-t, 1)}

        if args.only == "viz" or args.only is None:
            t = time.time()
            step_visualization()
            results_log["viz"] = {"status": "ok", "time": round(time.time()-t, 1)}

        if args.only == "report" or args.only is None:
            t = time.time()
            report_path = step_report_generation()
            results_log["report"] = {"status": "ok", "time": round(time.time()-t, 1)}

    except Exception as e:
        import traceback
        print(f"\n[错误] 实验中断: {e}")
        traceback.print_exc()
        results_log["error"] = str(e)

    total_time = time.time() - total_start
    print_banner("实验流程完成")
    print(f"  总耗时: {total_time/60:.1f} 分钟")
    for step, info in results_log.items():
        if step != "error":
            status = "✓" if info["status"] == "ok" else "✗"
            t = info.get("time", 0)
            print(f"  {status} {step:8s}  {t:.1f}s")
    print()

    # 保存运行日志
    from config import RESULTS_DIR
    log_file = os.path.join(RESULTS_DIR, "run_log.json")
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(results_log, f, ensure_ascii=False, indent=2)
    print(f"  运行日志已保存: {log_file}")


if __name__ == "__main__":
    main()
