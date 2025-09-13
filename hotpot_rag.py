import asyncio
from enum import Enum

import typer

from datasets import load_dataset
from tqdm import tqdm

from evaluation import evaluate_single_example
from llm import call_llm_with_tools
from tools import wiki_data_tool, wiki_data

class Effort(str, Enum):
    low = 'low'
    medium = 'medium'
    high = 'high'

class Method(str, Enum):
    agentic = 'agentic'
    naive = 'naive'


async def answer_one_question_naive(question: str, reasoning_effort: str= 'medium') -> str:
    chunks_text = await wiki_data.topk(question, k=10)
    full_prompt = (
        f"Context: \n\n"
        f"{chunks_text}\n\n"
        f"Question: \n\n"
        f"{question}\n\n"
        "answer the question based on the context."
        "after finishing crafting the answer, ONLY if it is a `yes` or `no` question, answer with `yes` or `no`. Otherwise, answer with the answer you crafted."
    )
    conversation=[{'role': 'user', 'content': full_prompt}]
    done = False
    while not done:
        conversation, done = await call_llm_with_tools(
            tools=[],
            reasoning_effort=reasoning_effort,
            conversation=conversation,
        )
    return conversation[-1]['content'][0]['text']

async def answer_one_question_with_tools(question: str, reasoning_effort: str = 'medium') -> str:
    full_prompt = (
        "You must use the wiki_data_tool to find relevant information and be able to answer accurately."
        "start with low `k` and increase it if you need more information."
        "make sure to use the right channel to make the tool calls."
        "after finishing crafting the answer, ONLY if it is a `yes` or `no` question, answer with `yes` or `no`. Otherwise, answer with the answer you crafted."
        f"Question: \n\n"
        f"{question}\n\n"
    )
    conversation=[{'role': 'user', 'content': full_prompt}]
    done = False
    while not done:
        conversation, done = await call_llm_with_tools(
            tools=[wiki_data_tool],
            reasoning_effort=reasoning_effort,
            conversation=conversation,
        )
    return conversation[-1]['content'][0]['text']


async def main(num_questions: int, concurrency_limit: int, method: str, reasoning_effort: str) -> None:
    semaphore = asyncio.Semaphore(concurrency_limit)
    eval_data = load_dataset('hotpotqa/hotpot_qa', 'fullwiki', split='validation')
    tasks = []
    progress_bar = tqdm(total=num_questions)

    async def evaluate_one_question(question: str, ground_truth: str):
        result = {
            'f1': 0,
            'em': 0,
            'precision': 0,
            'recall': 0,
            'prediction': '',
        }
        try:
            async with semaphore:
                if method == 'agentic':
                    prediction = await answer_one_question_with_tools(question, reasoning_effort=reasoning_effort)
                else:
                    prediction = await answer_one_question_naive(question, reasoning_effort=reasoning_effort)
                result['prediction'] = prediction
                metrics = evaluate_single_example(prediction, ground_truth)
                result.update(metrics)
        except Exception as e:
            import traceback
            traceback.print_exc()
            # from ipdb import set_trace; set_trace()
            print(f"Error answering question {question}: {e}")
        progress_bar.update(1)
        return result


    for i in range(min(num_questions, len(eval_data))):
        question = eval_data[i]['question']
        ground_truth = eval_data[i]['answer']
        tasks.append(evaluate_one_question(question, ground_truth))

    results = await asyncio.gather(*tasks)
    # Write results to JSONL file
    import json
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"hotpot_results_{method}_{reasoning_effort}_{timestamp}.jsonl"
    
    with open(filename, 'w') as f:
        for i, result in enumerate(results):
            # Add metadata to each result
            result_with_metadata = {
                'question_id': i,
                'question': eval_data[i]['question'],
                'ground_truth': eval_data[i]['answer'],
                'method': method,
                'reasoning_effort': reasoning_effort,
                **result
            }
            f.write(json.dumps(result_with_metadata) + '\n')
    
    print(f"Results saved to: {filename}")
    progress_bar.close()
    total_f1 = sum(result['f1'] for result in results)
    total_em = sum(result['em'] for result in results)
    average_f1 = total_f1 / len(results)
    average_em = total_em / len(results)
    print(f"Evaluation Results (n={num_questions}):")
    print(f"Average F1: {average_f1:.4f}")
    print(f"Average EM: {average_em:.4f}")
    return results


app = typer.Typer(help="HotpotQA RAG evaluation CLI")


@app.command("run")
def run(
    num_questions: int = typer.Option(
        9_999_999,
        "--num-questions",
        "-n",
        show_default=True,
        help="Number of questions to evaluate (capped at dataset size).",
    ),
    concurrency_limit: int = typer.Option(
        200,
        "--concurrency-limit",
        "-c",
        show_default=True,
        help="Maximum number of questions evaluated concurrently.",
    ),
    method: Method = typer.Option(
        Method.agentic,
        "--method",
        "-m",
        show_default=True,
        help="Inference method: 'agentic' uses the wiki_data tool; 'naive' relies on retrieved context only.",
    ),
    reasoning_effort: Effort = typer.Option(
        Effort.medium,
        "--reasoning-effort",
        "--effort",
        "-e",
        show_default=True,
        help="Model reasoning effort to request: 'low', 'medium', or 'high'.",
    ),
) -> None:
    """Run evaluation over HotpotQA using the selected method.

    This command evaluates a subset of the HotpotQA validation set using either an
    agentic (tool-using) approach or a naive approach that relies purely on retrieved
    context, with configurable concurrency and reasoning effort.
    """
    asyncio.run(main(
        num_questions=num_questions, 
        concurrency_limit=concurrency_limit,
        method=method.value, 
        reasoning_effort=reasoning_effort.value))


if __name__ == "__main__":
    app()