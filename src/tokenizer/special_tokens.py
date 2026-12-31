"""Special tokens for pretraining, chat and reasoning.

Special tokens are atomic control symbols within the text!

    - each one gets exactly one fixed id, placed after the BPE vocabulary
    - BPE never produces or splits them (they are not in the merge list),
    - their text is cut out of the corpus before BPE training, so no merge
      learns fragments like '<|' or 'endoftext' from the document separators,
    - BPETokenizer.encode only maps them to their ids when explicitly
      allowed (``allowed_special``). Otherwise the same text is encoded as plain
      bytes. This prevents a user from typing '<|im_end|>' into a prompt and
      thereby closing their chat turn (prompt/format injection).

Example of one reasoning sample in this format (ChatML style, the role
name after ``<|im_start|>`` is plain text). Details at https://tiktokenizer.vercel.app

    <|im_start|>system
    You are a helpful assistant.<|im_end|>
    <|im_start|>user
    What is 17 * 3?<|im_end|>
    <|im_start|>assistant
    <|thinking|>17 * 3 = 10 * 3 + 7 * 3 = 30 + 21 = 51<|/thinking|>
    <|answer|>51<|/answer|><|im_end|>
    <|endoftext|>

Attributes:
    ENDOFTEXT: Document boundary in pretraining (documents are packed into
        one stream separated by it); also a stop token at inference.
    PAD: Padding for batching. Its positions are masked out of the loss.
    IM_START: Starts a chat turn; followed by the role as plain text
        ('system', 'user', 'assistant', 'tool') and a newline.
    IM_END: Ends a chat turn; stop token for chat inference.
    THINKING_START: Opens the reasoning trace (chain of thought).
    THINKING_END: Closes the reasoning trace. Everything after it is what
        the user gets to see; the trace itself can be hidden or truncated.
    ANSWER_START: Opens the final answer. Makes answer extraction for
        verifiable rewards in RL (math, code) a trivial, robust parse.
    ANSWER_END: Closes the final answer.
    TOOL_CALL_START: Opens a tool call emitted by the model (e.g. JSON).
    TOOL_CALL_END: Closes a tool call.
    TOOL_RESULT_START: Opens a tool result inserted by the environment.
        Tool results are masked out of the loss (not written by the model).
    TOOL_RESULT_END: Closes a tool result.
    NUM_RESERVED_SPECIAL_TOKENS: Number of unused placeholder tokens.
    DEFAULT_SPECIAL_TOKENS: All of the above plus the reserved tokens, in
        id order.
"""

ENDOFTEXT = '<|endoftext|>'
PAD = '<|pad|>'

## chat turns
IM_START = '<|im_start|>'
IM_END = '<|im_end|>'

## reasoning
THINKING_START = '<|thinking|>'
THINKING_END = '<|/thinking|>'
ANSWER_START = '<|answer|>'
ANSWER_END = '<|/answer|>'

## tool use (agentic reasoning)
TOOL_CALL_START = '<|tool_call|>'
TOOL_CALL_END = '<|/tool_call|>'
TOOL_RESULT_START = '<|tool_result|>'
TOOL_RESULT_END = '<|/tool_result|>'

## Reserved placeholders: adding a new special token later (e.g. for
## fill-in-the-middle or images) then only means *renaming* a reserved one.
## The ids, the vocabulary size and thus the model's embedding matrix stay
## unchanged, so already trained checkpoints remain valid.
NUM_RESERVED_SPECIAL_TOKENS = 16


def reserved_special_tokens(count: int) -> list[str]:
    """Creates placeholder special tokens.

    Args:
        count: Number of placeholders.

    Returns:
        ['<|reserved_0|>', '<|reserved_1|>', ...] with ``count`` entries.
    """
    return [f'<|reserved_{i}|>' for i in range(count)]


DEFAULT_SPECIAL_TOKENS: list[str] = [
    ENDOFTEXT,
    PAD,
    IM_START,
    IM_END,
    THINKING_START,
    THINKING_END,
    ANSWER_START,
    ANSWER_END,
    TOOL_CALL_START,
    TOOL_CALL_END,
    TOOL_RESULT_START,
    TOOL_RESULT_END,
] + reserved_special_tokens(NUM_RESERVED_SPECIAL_TOKENS)
