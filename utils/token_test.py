import ollama
import time
import os
import argparse
import statistics

# Clear proxy environment variables that may interfere with local Ollama connections
for proxy in ['http_proxy', 'https_proxy', 'all_proxy', 'ALL_PROXY']:
    if proxy in os.environ:
        del os.environ[proxy]

# 11 default benchmark prompts; the first is used as warm-up and discarded from averages
PROMPTS = [
    # 1. Warm-up prompt (discarded)
    "Hello, please give a brief self-introduction.",
    # 2. Knowledge Q&A
    "Explain what a Large Language Model (LLM) is and list three main application areas.",
    # 3. Story outline
    "Write a short story outline about a small cat exploring a futuristic city.",
    # 4. Code generation
    "Write a Python function that computes the sum of all even numbers in a list.",
    # 5. Translation
    "Translate this sentence into German: 'Technological progress has greatly changed how people live.'",
    # 6. Logical reasoning
    "You have three boxes labeled 'Apples', 'Oranges', and 'Apples and Oranges'. Every label is wrong. If you draw one fruit from the box labeled 'Apples and Oranges' and get an apple, how can you determine the contents of all three boxes?",
    # 7. Copywriting
    "Write a catchy slogan for an energy drink called 'Stardust'.",
    # 8. Summarization
    "Summarize the following paragraph in one sentence: 'Artificial intelligence (AI) is a broad field of computer science dedicated to building machines capable of performing tasks that typically require human intelligence, such as learning, reasoning, problem solving, perception, and language understanding. AI can be divided into narrow AI, which focuses on specific tasks, and general AI, which matches human-level cognitive ability.'",
    # 9. Role-playing
    "Act as an experienced travel guide and recommend three Asian countries for solo backpackers with brief reasons.",
    # 10. Structured output
    "Create a Markdown table comparing the pros and cons of three fictional smartphone models.",
    # 11. Poetry
    "Write a four-line poem about a starry night sky."
]


def benchmark_ollama_model(model_name, prompt_text, verbose=False):
    """
    Call a local Ollama model and return its (tokens_per_second, duration_s) metrics,
    or None on error.
    """
    try:
        response = ollama.chat(
            model=model_name,
            messages=[{'role': 'user', 'content': prompt_text}],
            stream=False
        )

        if 'total_duration' not in response or 'eval_count' not in response:
            print("Error: API response is missing performance metrics.")
            return None

        duration_ns = response.get('total_duration', 0)
        duration_s = duration_ns / 1_000_000_000

        generated_tokens = response.get('eval_count', 0)

        if duration_s > 0:
            tokens_per_second = generated_tokens / duration_s
        else:
            tokens_per_second = float('inf')

        if verbose:
            print("\n--- Model Reply ---")
            assistant_message = response.get('message', {}).get('content', '')
            print(assistant_message)
            print("-" * 50)

        return (tokens_per_second, duration_s)

    except Exception as e:
        print(f"\nError calling model '{model_name}': {e}")
        return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Run a multi-prompt token throughput benchmark on a local Ollama model.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        'model_name',
        type=str,
        help="Local Ollama model name to benchmark (e.g., 'qwen3:1.7b' or 'llama3')."
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help="Print the full model reply for each prompt."
    )
    args = parser.parse_args()

    results_tps = []
    results_duration = []

    print(f"--- Benchmarking model '{args.model_name}' ---")
    print(f"Running {len(PROMPTS)} prompts total.")
    print("-" * 50)

    for i, prompt in enumerate(PROMPTS):
        current_prompt_num = i + 1
        print(f"\n[ {current_prompt_num}/{len(PROMPTS)} ] Running prompt...")
        print(f"Prompt: \"{prompt[:80].replace(os.linesep, ' ')}...\"")

        result = benchmark_ollama_model(
            model_name=args.model_name,
            prompt_text=prompt,
            verbose=args.verbose
        )

        if result:
            tps, duration = result
            print(f"Done! Rate: {tps:.2f} tokens/s, Elapsed: {duration:.4f} s")

            if i == 0:
                print(">>> Warm-up run (excluded from final average).")
            else:
                results_tps.append(tps)
                results_duration.append(duration)
        else:
            print(f">>> Prompt {current_prompt_num} failed; skipping.")
            if i == 0:
                print("!!! Warm-up failed. Check that Ollama is running and the model name is valid.")
                exit(1)

    if not results_tps:
        print("\n--- Benchmark finished with no valid results ---")
        print("Please verify the model responds normally to subsequent prompts.")
    else:
        avg_tps = statistics.mean(results_tps)
        avg_duration = statistics.mean(results_duration)

        print("\n" + "=" * 50)
        print("--- Benchmark Summary ---")
        print(f"Model: {args.model_name}")
        print(f"Measured prompts: {len(results_tps)} (warm-up excluded)")
        print(f"\n=> Average token rate : {avg_tps:.2f} tokens/s")
        print(f"=> Average latency    : {avg_duration:.4f} s")
        print("=" * 50)
