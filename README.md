*This project has been created as part of the 42 curriculum by ptsitova*

# Call Me Maybe

A function-calling tool for small language models. It takes natural-language
prompts ("What is the sum of 2 and 3?") and produces **guaranteed-valid** JSON
function calls (`{"name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}`)
using a compact LLM combined with **constrained decoding** — a technique that
forces the model, token by token, to stay within the grammar of the expected
output.

## Description

Large language model APIs drive their "function calling" feature with
techniques that guarantee output that is both syntactically valid JSON and
semantically valid for the declared function schemas. This project
reimplements that mechanism from scratch, on a small local model, without
using any high-level helper library:

- **Input**: a JSON file of function definitions (name, description, typed
  parameters) and a JSON file of user prompts.
- **Output**: a JSON file with one generated function call per prompt.
- **Constraint**: every generated call is *guaranteed* to match the function
  schema — the model is simply not allowed to produce anything else.

The interesting part is that a small (0.6B-parameter) model on its own
frequently produces malformed JSON, invents function names, or omits
parameters. Constraining the decoding at the vocabulary level fixes all of
that structurally.

## Instructions

### Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (dependency and virtualenv management)

### Installation

```bash
git clone <repository-url> && cd g_callmemaybe
make install        # creates .venv and installs all dependencies
```

### Running

```bash
make run
# or, directly:
uv run python -m src
```

Input files are read from `data/input/` and results are written to
`data/output/function_calling_results.json`. Paths can be overridden:

```bash
uv run python -m src \
  --functions_definition path/to/functions.json \
  --input path/to/prompts.json \
  --output path/to/results.json
```

### Other Makefile targets
   Target | Description |
 |---|---|
 | `make install` | Create the virtual environment and install dependencies |
 | `make run`     | Run the pipeline on the default input files |
 | `make debug`   | Run under the pdb debugger |
 | `make lint`    | flake8 + mypy (must pass with zero errors) |
 | `make clean`   | Remove caches and generated output |
 | `make fclean`  | `clean` + remove the virtual environment |
 | `make test`    | Run the unit test suite with pytest |

## Algorithm Explanation: Constrained Decoding

The core problem: an LLM generates text one **token** at a time, picking the
next token from a probability distribution over its whole vocabulary. Nothing
in that mechanism guarantees the result parses as JSON, let alone matches a
function schema.

Constrained decoding solves this by **filtering the vocabulary at every
step**. The decoder only ever considers tokens that keep the text on a path
toward a valid function call. The pipeline works in three stages:

### 1. Function selection

For each prompt, the LLM first chooses which function to call. The prompt
lists only function names and descriptions (compact, cheap), and the
generation is constrained so the output can only ever be a prefix of one of
the known function names — the model physically cannot select an unknown
function.

### 2. Schema-constrained parameter generation

Once the function is chosen, the decoder generates the full call token by
token:

1. Take the model's logits (scores for every token in the vocabulary).
2. For each high-scoring token, form the candidate text
   `current_text + token`.
3. Run the candidate through a hand-written **schema state machine** that
   classifies the text as a valid prefix of a function call or not
   (invalid prefixes are rejected).
4. Emit the highest-scoring token that passes the check.

The state machine (`src/decoder/schema_validator.py`) tracks where we are in
the JSON document: expecting the `"name"` key, a function name, the
`"parameters"` key, inside the parameters object expecting a parameter name
/ value / separator, and finally the closing braces. It validates, among
other things:

- Only declared parameter names are accepted (unseen or misspelled keys are
  rejected, as are duplicate keys).
- Values match the declared type: strings must be valid JSON strings with
  legal escapes; numbers must be valid JSON numbers (leading zeros,
  malformed exponents, and double decimal points are rejected); booleans
  must be `true`/`false`.
- All declared parameters must be present before the object may close
  (functions with zero parameters accept an empty object).
- Generation is complete only when the full call closes with both braces.

Because invalid tokens are rejected *before* emission, malformed output is
impossible by construction — no post-hoc "retry until it parses" loop is
needed.

### 3. Anti-repetition guard

Small models occasionally lock into a greedy loop (emitting the same token
forever inside a long string, where any character is schema-valid). The
decoder forbids a token that would repeat the same token id three times in a
row; the next-best valid token is chosen instead. This breaks loops without
harming legitimate repetition (e.g. the digit `4` in `144`).

## Design Decisions

- **Filtering at the vocabulary level, not output repair.** Alternative
  designs generate freely and re-prompt/repair when `json.loads` fails.
  Filtering guarantees validity by construction and never wastes a forward
  pass on doomed generations.
- **Two-stage generation (selection, then parameters).** A single prompt
  containing all function schemas is slow: every forward pass reprocesses
  the whole schema dump. Splitting it means the expensive token loop runs
  over a prompt containing only the *selected* function's schema — a
  3–5× reduction in runtime, with the trade-off of one extra short
  generation.
- **A hand-written state machine over a generic JSON prefix parser.** A
  generic "is this valid JSON so far?" parser (also implemented) cannot
  reject schema-level errors such as unknown function names or wrong
  parameter types. The state machine checks schema and syntax in one pass.
- **pydantic for all data models.** Function definitions, prompts, and
  results are pydantic models, giving validation and clear error messages
  at the input/output boundaries (including rejecting prompt entries with
  unknown or missing keys).
- **Greedy decoding with a repetition guard.** Temperature sampling
  introduces run-to-run variance; greedy + guard proved deterministic and
  accurate on the test prompts.
- **Fail-safe per prompt.** A generation that cannot complete (e.g. hits
  the token budget) is logged and skipped rather than crashing the run;
  the other prompts still produce results. Structural input errors (missing
  files, invalid JSON) abort with a clean error message and non-zero exit.

## Performance Analysis

Measured on the 11-prompt development set (functions: add, greet, reverse
string, square root, regex substitution):

- **Validity**: 100% of completed generations produce schema-valid calls;
  this is guaranteed by construction, not observed by luck.
- **Accuracy**: function selection and parameter extraction are correct on
  all 11 development prompts, including multi-token string parameters and
  regex values (`\\d+`, `[aeiouAEIOU]`).
- **Speed**: ~2.4 minutes for the full 11-prompt run (roughly 13–41 tokens
  generated per prompt at ~0.5s per forward pass), well within the
  5-minute limit for the graded run.
- **Reliability**: input validation, per-prompt error isolation, and the
  anti-repetition guard make silent failures unlikely; edge cases
  (empty prompt lists, zero-parameter functions, scientific-notation
  numbers, boolean values, illegal string escapes) are covered by unit
  tests.

## Challenges Faced

1. **Speed.** The naive pipeline re-ran a full forward pass over the entire
   growing sequence for every token, and the prompt contained all function
   schemas. Splitting generation into a selection stage and a
   single-schema generation stage cut the runtime by ~3–5×.
2. **Greedy repetition loops.** During long string values (where the schema
   permits any character), the model sometimes emitted the same token
   hundreds of times. Solved with the three-in-a-row repetition guard.
3. **Digit corruption from an overly strict guard.** The first version of
   the guard forbade *any* reuse of the last two tokens — which silently
   corrupted digit repetition (`144` became `143`). Refined to only block a
   third consecutive identical token.
4. **Number-prefix validation bugs.** The initial number-prefix checker
   conflated decimal points with exponent markers (making `1.5e-3`
   impossible to generate) and rejected signed exponents. Both were caught
   by unit tests and fixed.
5. **Illegal string escapes.** A JSON string can only contain specific
   escape sequences; without a whitelist check the model could emit `\d`
   (invalid JSON) instead of `\\d`. The prefix validator now enforces legal
   escapes during generation.
6. **Type fidelity.** For `number`-typed parameters the model naturally
   emits `3` (an integer literal); expected outputs use `3.0`. A final
   type-matching step converts values to the types declared in the
   function definition.

## Testing Strategy

- **Unit tests (pytest, 24 tests)** covering:
  - input loading and validation (missing files, invalid JSON, wrong
    structure, duplicate function names, unsupported types);
  - the schema state machine (partial names, parameter names/values/
    separators, zero-parameter functions, booleans, string escapes,
    number edge cases including scientific notation, required parameters,
    duplicate keys);
  - output writing (nested paths, empty results, unwritable targets);
  - type matching (number parameters serialized as floats).
- **Manual end-to-end runs** on the development prompt set, checking the
  generated output file against the expected calls.
- **Lint/type checking**: flake8 and mypy (strict flags) must pass with
  zero errors.

## Example Usage

Given `data/input/functions_definition.json`:

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return the sum.",
    "parameters": {
      "a": {"type": "number"},
      "b": {"type": "number"}
    },
    "returns": {"type": "number"}
  }
]
```

and `data/input/function_calling_tests.json`:

```json
[
  {"prompt": "What is the sum of 2 and 3?"},
  {"prompt": "Greet shrek"}
]
```

running `make run` produces `data/output/function_calling_results.json`:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  }
]
```

## Resources

### References

- [Constrained decoding / grammar-constrained generation (outlines
  concepts)](https://github.com/dottxt-ai/outlines) — practical library
  implementing the same idea; useful to understand the approach.
- [JSON Schema specification](https://json-schema.org/specification) — the
  type vocabulary (`number`, `integer`, `string`, `boolean`) used for
  function definitions.
- [OpenAI function calling guide](https://platform.openai.com/docs/guides/function-calling) —
  the production feature this project reimplements.
- [Hugging Face transformers generation strategies](https://huggingface.co/docs/transformers/generation_strategies) —
  background on logits, sampling, and constrained generation.
- [pydantic documentation](https://docs.pydantic.dev/) — data validation.

### AI Usage

AI assistants were used throughout the project as a development aid:

- **Architecture and design review**: discussing the two-stage generation
  split and the vocabulary-filtering approach, and its performance
  implications.
- **Debugging**: analyzing crashes and output corruption (indentation
  errors, greedy repetition loops, number-prefix validator bugs) from
  error traces and timing data.
- **Testing**: drafting the pytest edge-case suite (later verified and
  extended manually); one test expectation was itself corrected based on
  results.
- **Documentation**: structuring this README; all technical claims were
  verified against the actual code and measurements.

All generated code was reviewed, tested, and understood by the author; the
design decisions and trade-offs described above were evaluated and
validated experimentally during development.
```

---

## Resources
This is a list of multiple resources use through out the life-cycle of the project

### LLM
- [Constrained Decoding](https://www.aidancooper.co.uk/constrained-decoding/)
- [Implementing Constrained Decoding](https://medium.com/@albersj66/part-6-implementing-constrained-decoding-for-phi-3-vision-2c72a1be6a17)
- [Function calling with LLMs](https://www.promptingguide.ai/applications/function_calling)
- [Understand Tokens](https://learn.microsoft.com/en-us/dotnet/ai/conceptual/understanding-tokens)
- [LLMs -WIKI](https://en.wikipedia.org/wiki/Large_language_model)
- [How do LLMs work](https://medium.com/data-science-at-microsoft/how-large-language-models-work-91c362f5b78f)
- [Structured Output from LLMs](https://www.youtube.com/watch?v=xpvFinvqRCA)
- [Qwen Model](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Qwen Docs](https://qwen.readthedocs.io/en/latest/getting_started/concepts.html)
- [How Constrained Decoding Works](https://medium.com/@sebuzdugan/make-invalid-json-impossible-how-constrained-decoding-actually-works-5a512106396a)

### VENV
- [UV and Environments](https://docs.astral.sh/uv/pip/environments/)
- [Writing your pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)

### Python Specifics
- [Argparse library](https://docs.python.org/3/library/argparse.html)
- [Argparse tutorial](https://www.youtube.com/watch?v=tirLko5urBo)
- [Working with JSON data in Python](https://realpython.com/python-json/)
- [Using Qwen in Python](https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html)
- [Pytorch Doc](https://pytorch.org/)
- [Regular Expressions in Python](https://www.youtube.com/watch?v=wnuBwl2ekmo)
- [Python RegEx](https://www.w3schools.com/python/python_regex.asp)

---

## AI Usage

**AI was NOT used to generate code.** All function implementations were written by Martin™.

**Where AI was used:**
- Explaining complex concepts related to LLM's
- Help fix unprecedented errors due to the LLM probability of choosing logits
- Suggested constrained decoding approaches for more accurate results
- Provided commands and guidance into optimizing the computer for installing all dependencies
- Writting accurate docstrings
- Suggesting best way of organizing the files and functions within them for clarity and
readability

This README.md file was done by **human fingers, sweat and tears**. No AI wrote a single
line of text :)

---