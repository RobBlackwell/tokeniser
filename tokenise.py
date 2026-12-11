#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "transformers>=4.50",
# ]
# ///

"""Print the tokens produced by a language-model tokenizer."""

import argparse
import json
import os
import sys

# Only tokenizers are needed, so silence transformers' "PyTorch was not found" notice.
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

# Short names for common tokenizers: name -> (Hugging Face repo, models it covers).
# Anything else passed to --tokeniser is used as a Hugging Face repo id.
TOKENISERS = {
    "gemma3": ("google/gemma-3-1b-it", "Gemini 2.0, 2.5, 3 (gated: needs HF login)"),
    "gemma4": ("google/gemma-4-E4B-it", "Gemini 3.1 and later"),
    "o200k": ("openai/gpt-oss-20b", "OpenAI GPT-4o, GPT-4.1, GPT-5, o-series"),
    "qwen3": ("Qwen/Qwen3-8B", "Qwen 3"),
    "deepseek3": ("deepseek-ai/DeepSeek-V3", "DeepSeek V3, R1"),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral 7B v0.3"),
    "phi4": ("microsoft/Phi-4-mini-instruct", "Microsoft Phi-4 mini"),
}

EPILOG = f"""\
short names:
{chr(10).join(f"  {name:<11}{covers}" for name, (_, covers) in TOKENISERS.items())}

Any other value is loaded as a Hugging Face repo id, e.g. Qwen/Qwen3-8B.
Most model repos include their tokenizer: https://huggingface.co/models

Not supported: Claude (tokenizer unpublished; use Anthropic's count_tokens API)
and GPT-4 / GPT-3.5 (cl100k_base; use https://github.com/openai/tiktoken).

Which tokenizer a model uses:
  Gemini  https://cloud.google.com/vertex-ai/generative-ai/docs/learn/models
  OpenAI  https://github.com/openai/tiktoken/blob/main/tiktoken/model.py
"""


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    repo = TOKENISERS[name.lower()][0] if name.lower() in TOKENISERS else name
    return AutoTokenizer.from_pretrained(repo)


def tokenise(tokenizer, text: str) -> list[tuple[int, str]]:
    # Slice the input by each token's offsets: decoding ids one at a time drops
    # the leading space from SentencePiece tokens such as Mistral's "▁token".
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    spans = encoding["offset_mapping"]

    # Each token takes the text from its start to the next token's start, so
    # joining the pieces always reproduces the input. Tokens that share a
    # character (byte-level pieces of it, or SentencePiece's added "▁" prefix)
    # give it whole to the last of them; the others get "".
    starts = [0]
    for start, _ in spans[1:]:
        starts.append(max(start, starts[-1]))
    starts.append(len(text))

    return [
        (token_id, text[starts[i] : starts[i + 1]]) for i, token_id in enumerate(ids)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Tokenise stdin using a language model tokenizer.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-t",
        "--tokeniser",
        required=True,
        help="a short name (see below) or a Hugging Face repo id",
    )
    parser.add_argument(
        "--jsonl",
        action="store_true",
        help='read JSON lines with "id" and "text"; write "id", "tokens", "token_ids"',
    )
    args = parser.parse_args()

    try:
        tokenizer = load_tokenizer(args.tokeniser)
    except Exception as exc:
        print(f"tokenise: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.jsonl:
        for line_no, line in enumerate(sys.stdin, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                tokens = tokenise(tokenizer, record["text"])
            except Exception as exc:
                print(f"tokenise: line {line_no}: {exc!r}", file=sys.stderr)
                sys.exit(1)
            output = {
                "id": record.get("id"),
                "tokens": [piece for _, piece in tokens],
                "token_ids": [token_id for token_id, _ in tokens],
            }
            print(json.dumps(output, ensure_ascii=False))
        return

    tokens = tokenise(tokenizer, sys.stdin.read())
    for token_id, piece in tokens:
        print(f"{token_id}\t{json.dumps(piece, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
