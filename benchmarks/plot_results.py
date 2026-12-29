import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot benchmark JSON results")
    parser.add_argument("input", nargs="+", help="Benchmark JSON files")
    parser.add_argument("--output", default="benchmark-results/throughput.png")
    args = parser.parse_args()
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install matplotlib to plot benchmark results") from error

    figure, axis = plt.subplots()
    plotted = False
    for filename in args.input:
        path = Path(filename)
        with path.open("r", encoding="utf-8") as result_file:
            results = json.load(result_file)
        if not isinstance(results, list):
            continue
        concurrency = [row["concurrency"] for row in results]
        throughput = [row["tokens_per_second"] for row in results]
        axis.plot(concurrency, throughput, marker="o", label=path.stem)
        plotted = True
    if not plotted:
        raise ValueError("No concurrency benchmark results were found in the input files")
    axis.set_xlabel("Concurrent requests")
    axis.set_ylabel("Generated tokens per second")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)


if __name__ == "__main__":
    main()
