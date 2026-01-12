import argparse
import os

from evoagentx.integrations.fastgpt.client import FastGPTClient, FastGPTClientConfig
from evoagentx.integrations.fastgpt.eval import FastGPTEvalConfig, FastGPTEvalRunner, load_jsonl, save_report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default=os.getenv("FASTGPT_BASE_URL", "http://localhost:3000"))
    p.add_argument("--api-key", default=os.getenv("FASTGPT_API_KEY", ""))
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="fastgpt_eval_report.json")
    p.add_argument("--chat-id-prefix", default=os.getenv("FASTGPT_EVAL_CHAT_PREFIX", "eval"))
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--no-detail", action="store_true")
    p.add_argument("--trace-modules", action="store_true")
    args = p.parse_args()

    if not args.api_key:
        raise SystemExit("Missing --api-key or FASTGPT_API_KEY")

    client = FastGPTClient(FastGPTClientConfig(base_url=args.base_url, api_key=args.api_key))
    try:
        data = load_jsonl(args.dataset)
        runner = FastGPTEvalRunner(
            client,
            FastGPTEvalConfig(
                chat_id_prefix=args.chat_id_prefix,
                detail=not args.no_detail,
                max_samples=args.max_samples,
                trace_modules=args.trace_modules,
            ),
        )
        report = runner.evaluate(data)
        save_report(report, args.out)
        s = report.summary
        print(
            f"samples={s['samples']} success={s['success']} failed={s['failed']} em={s['em']:.3f} f1={s['f1']:.3f} avg_latency_s={s['avg_latency_s']:.2f} avg_points={s['avg_points']} avg_tokens={s['avg_tokens']}",
            flush=True,
        )
        print(os.path.abspath(args.out), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()

