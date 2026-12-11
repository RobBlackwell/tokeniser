# tokenise

Print the tokens a language-model tokenizer produces for text on stdin.

Requires [uv](https://docs.astral.sh/uv/); dependencies are installed automatically.

## Usage

```sh
echo "Hello, world" | ./tokenise.py -t o200k
```

Output is one token per line: `<id>\t<JSON-quoted text>`.

`-t` takes a short name (`gemma3`, `gemma4`, `o200k`, `qwen3`, `deepseek3`, `mistral`, `phi4`) or any Hugging Face repo id. Run `./tokenise.py -h` for what each short name covers.

### JSON lines

```sh
echo '{"id": 1, "text": "Hello"}' | ./tokenise.py -t qwen3 --jsonl
```

Reads `{"id", "text"}` per line and writes `{"id", "tokens", "token_ids"}`.

Token strings are sliced from the input, so joining them reproduces the text exactly. When a tokenizer splits one character across several byte-level tokens, the last token holds the whole character and the others are empty strings.

## Not supported

Claude (tokenizer unpublished) and GPT-4 / GPT-3.5 (`cl100k_base`; use [tiktoken](https://github.com/openai/tiktoken)).
