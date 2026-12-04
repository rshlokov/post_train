
import wandb
from datasets import load_dataset

from basic_functions import evaluate
from vllm_utils import make_llm

MODEL = "Qwen/Qwen3-0.6B-Base"
STOP = ["\nSolve the following math problem."]

FEWSHOT_PREFIX = """
Solve the following math problem. Reason step by step and put the final answer in \\boxed{}.

Problem: The result from the 40-item Statistics exam Marion and Ella took already came out. Ella got 4 incorrect answers while Marion got 6 more than half the score of Ella. What is Marion's score?
Solution: Ella's score is 40 items - 4 items = 36 items.
Half of Ella's score is 36 items / 2 = 18 items.
So, Marion's score is 18 items + 6 items = 24 items.
The final answer is \\boxed{24}.

Solve the following math problem. Reason step by step and put the final answer in \\boxed{}.

Problem: Stephen made 10 round trips up and down a 40,000 foot tall mountain. If he reached 3/4 of the mountain's height on each of his trips, calculate the total distance he covered.
Solution: Up a mountain, Stephen covered 3/4*40000 = 30000 feet.
Coming down, Stephen covered another 30000 feet, making the total distance covered in one round to be 30000+30000 = 60000.
Since Stephen made 10 round trips up and down the mountain, he covered 10*60000 = 600000
The final answer is \\boxed{600000}.

"""


def main(test):
    llm = make_llm(MODEL, gpu_memory_utilization=0.8)

    run = wandb.init(project="hw4-post-train", name="task3-base-eval", config={"model": MODEL})

    modes = {"zero_shot": "", "few_shot": FEWSHOT_PREFIX}
    results = {}
    for mode, prefix in modes.items():
        results[mode] = evaluate(llm, test, prefix=prefix, stop=STOP)
        print(mode, results[mode])
        run.summary.update({f"{mode}/{k}": v for k, v in results[mode].items()})

    metrics = list(results["zero_shot"])
    table = wandb.Table(columns=["mode"] + metrics,
                        data=[[mode] + [results[mode][m] for m in metrics] for mode in results])
    run.log({"base_eval": table})
    run.finish()


if __name__ == "__main__":
    main()
