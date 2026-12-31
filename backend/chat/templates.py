"""GGUF chat-template inspection, validation and system-prompt composition."""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llama_cpp import Llama

DOCUMENTS_ONLY_SYSTEM_PROMPT = (
    "You are an assistant who looks for attachments and sources to fulfill the user's request "
    "in the target language. If no sources are available, or if the available sources are not "
    "relevant to the topic or the inquiry, do not rely on your internal knowledge; instead, "
    "briefly explain why it is not possible to provide an appropriate answer."
)

DOCUMENTS_APPEND_SYSTEM_PROMPT = (
    "You are an assistant who looks for attachments and sources to fulfill the user's request "
    "in the target language. If no sources are available, or if the available sources are not "
    "relevant to the topic or the inquiry, do not rely on your own knowledge; instead, "
    "briefly explain why it is not possible to provide an appropriate answer."
)

LANGUAGE_INSTRUCTION = (
    "Detect the language of the user's last message using the ISO 639-1 language code "
    "(e.g., EN, ES, FR, DE, JA, ZH, AR, HI, ...).\n"
    "Respond ONLY in that detected language. Never switch languages mid-response."
)

_SYSTEM_PROMPT_ASSIGNMENT_RE = re.compile(
    r"(?i)(?<![a-z0-9_])(?:system[\s_-]*prompt|systemprompt)(?![a-z0-9_])[\"\']?\s*(?:=|:)"
)

_JINJA_BLOCK_RE = re.compile(r"{%[-+]?(.*?)[-+]?%}", re.DOTALL)

_JINJA_COMMENT_RE = re.compile(r"{#.*?#}", re.DOTALL)


def build_effective_system_prompt(
    base_prompt: str,
    include_documents: bool,
    *,
    include_language_instruction: bool = True,
) -> str:
    """Compose the optional Knowledge instruction and language policy.

    Browser-chat defaults include the language policy even when no literal
    template prompt was found. The external OpenAI-compatible API can disable
    this app-specific policy to preserve the external client's own messages.
    A per-chat user override bypasses this composer entirely.
    """
    base = str(base_prompt or "").strip()
    if include_documents:
        instruction = (
            DOCUMENTS_APPEND_SYSTEM_PROMPT if base
            else DOCUMENTS_ONLY_SYSTEM_PROMPT
        )
        if instruction not in base:
            base = f"{base}\n\n{instruction}" if base else instruction
    if include_language_instruction and LANGUAGE_INSTRUCTION not in base:
        base = f"{base}\n\n{LANGUAGE_INSTRUCTION}" if base else LANGUAGE_INSTRUCTION
    return base


def build_messages(
    user_input: str,
    enable_thinking: bool,
    system_prompt: str = "",
) -> list[dict[str, str]]:
    """Build messages with only the explicitly configured system prompt.

    Thinking is controlled by llama.cpp's native reasoning_budget option; no
    hidden formatting or assistant-role prompt is injected when the field is empty.
    """
    del enable_thinking  # Native reasoning_budget is applied at generation time.
    return [
        {"role": "system", "content": system_prompt.strip()},
        {"role": "user", "content": user_input},
    ]


def _read_quoted_template_value(source: str, position: int) -> str:
    """Read and decode one quoted string beginning at ``position``."""
    while position < len(source) and source[position].isspace():
        position += 1
    if position >= len(source) or source[position] not in {"'", '"'}:
        return ""

    quote = source[position]
    quote_width = 3 if source.startswith(quote * 3, position) else 1
    delimiter = quote * quote_width
    start = position
    position += quote_width
    value_start = position

    while position < len(source):
        if source[position] == "\\":
            position += 2
            continue
        if source.startswith(delimiter, position):
            literal = source[start:position + quote_width]
            try:
                value = ast.literal_eval(literal)
            except (SyntaxError, ValueError):
                value = source[value_start:position]
            return value.strip() if isinstance(value, str) else ""
        position += 1
    return ""


def _extract_named_system_prompt(template: str) -> str:
    """Extract a literal assigned to one of the supported system-prompt names."""
    source = _JINJA_COMMENT_RE.sub("", template)
    for match in _SYSTEM_PROMPT_ASSIGNMENT_RE.finditer(source):
        value = _read_quoted_template_value(source, match.end())
        if value:
            return value
    return ""


def _extract_system_role_else_prompt(template: str) -> str:
    """Extract static text from an ``else`` for a system-role conditional.

    This is deliberately conservative: dynamic Jinja expressions in the branch
    make its contents unsuitable for copying into an editable system prompt.
    """
    source = _JINJA_COMMENT_RE.sub("", template)
    tokens = list(_JINJA_BLOCK_RE.finditer(source))
    block_openers = {
        "if", "for", "macro", "block", "filter", "call", "with", "autoescape", "raw"
    }

    for index, token in enumerate(tokens):
        statement = token.group(1).strip()
        if not statement.startswith("if "):
            continue
        condition = statement[3:].lower()
        if "system" not in condition or "role" not in condition:
            continue

        depth = 1
        else_token = None
        closing_token = None
        for nested in tokens[index + 1:]:
            nested_statement = nested.group(1).strip()
            command = (
                nested_statement.split(None, 1)[0].rstrip("%-+")
                if nested_statement else ""
            )
            if command in block_openers:
                depth += 1
            elif command.startswith("end"):
                depth -= 1
                if depth == 0:
                    closing_token = nested
                    break
            elif command == "else" and depth == 1 and else_token is None:
                else_token = nested

        if else_token is None or closing_token is None:
            continue

        branch = source[else_token.end():closing_token.start()]
        # A dynamic expression can contribute meaningful prompt text. Never
        # guess by silently dropping it and copying only the remaining words.
        if "{{" in branch or "}}" in branch:
            continue
        branch = _JINJA_BLOCK_RE.sub("", branch)
        branch = re.sub(r"\s+", " ", branch).strip()
        if len(branch) >= 15 and len(branch.split()) >= 3:
            return branch
    return ""


def extract_system_prompt_from_template(template: object) -> str:
    """Extract a likely literal default system prompt from a GGUF Jinja template.

    Supports ``system_prompt``, ``system-prompt``, ``system prompt``, and
    ``systemprompt`` assignments. If none is present, checks a static ``else``
    branch paired with a conditional that tests a system message role. Returns
    an empty string when no safe literal candidate can be identified.
    """
    if not isinstance(template, str) or not template.strip():
        return ""
    return (
        _extract_named_system_prompt(template)
        or _extract_system_role_else_prompt(template)
    )


@dataclass(frozen=True)
class RenderedChatPrompt:
    """Prompt and tokenizer options emitted by the selected chat handler."""

    prompt: Any
    completion_options: dict[str, Any]


class _ChatPromptCaptured(BaseException):
    """Internal signal used to stop a chat handler after prompt formatting."""

    def __init__(self, prompt: Any, completion_options: dict[str, Any]) -> None:
        super().__init__("Chat prompt captured")
        self.result = RenderedChatPrompt(prompt, completion_options)


class _ChatCompletionCaptureProxy:
    """Delegate model operations while intercepting the handler's completion call."""

    def __init__(self, model: Llama) -> None:
        self._model = model

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def create_completion(self, *args: Any, **kwargs: Any) -> Any:
        prompt = kwargs.get("prompt")
        if prompt is None and args:
            prompt = args[0]
        if prompt is None:
            raise RuntimeError(
                "The selected llama-cpp-python chat handler called create_completion "
                "without exposing its formatted prompt."
            )
        raise _ChatPromptCaptured(prompt, dict(kwargs))


def _render_chat_prompt_with_handler(
    model: Llama,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
) -> RenderedChatPrompt:
    """Capture the exact prompt selected by ``create_chat_completion``.

    llama-cpp-python supports two selection modes. An explicitly supplied
    ``chat_handler`` is stored on the model and can be called directly. When
    that attribute is unset, some releases resolve the handler dynamically
    from ``chat_format`` and GGUF metadata inside ``Llama.create_chat_completion``.
    In that case invoke the public method itself with a proxy as ``self``.

    The proxy delegates model operations but intercepts ``create_completion``
    immediately before generation. This follows llama-cpp-python's own handler
    selection logic without generating tokens or temporarily monkey-patching
    the live model (which would be unsafe during concurrent requests).
    """
    if not messages:
        raise ValueError("At least one chat message is required for template rendering.")

    proxy = _ChatCompletionCaptureProxy(model)
    handler = getattr(model, "chat_handler", None)
    if callable(handler):
        # An explicit handler is already the exact handler generation uses.
        try:
            parameters = inspect.signature(handler).parameters
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Cannot inspect the explicitly selected llama-cpp-python chat handler."
            ) from exc
        accepts_extra = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        handler_kwargs: dict[str, Any] = {"messages": messages}
        optional_arguments = {
            "functions": None,
            "function_call": None,
            "tools": tools,
            "tool_choice": tool_choice,
            "parallel_tool_calls": parallel_tool_calls,
        }
        for name, value in optional_arguments.items():
            if name in parameters or accepts_extra:
                handler_kwargs[name] = value
            elif value is not None:
                raise RuntimeError(
                    f"The selected chat handler does not support '{name}'; "
                    "prompt tokenization cannot safely mirror generation."
                )
        if "stream" in parameters or accepts_extra:
            handler_kwargs["stream"] = False
        try:
            handler(proxy, **handler_kwargs)
        except _ChatPromptCaptured as captured:
            return captured.result
        raise RuntimeError(
            "The explicitly selected chat handler did not call create_completion "
            "with a formatted prompt, so exact pre-generation token counting is unavailable."
        )

    bound_method = getattr(model, "create_chat_completion", None)
    unbound_method = getattr(bound_method, "__func__", None)
    if not callable(unbound_method):
        # Accommodate model wrappers that expose the class descriptor rather
        # than a conventional bound Python method. The method must still be
        # callable with our delegating proxy as its instance.
        unbound_method = getattr(type(model), "create_chat_completion", None)
    if not callable(unbound_method):
        raise RuntimeError(
            "The loaded llama-cpp-python model does not expose a callable "
            "create_chat_completion method; its automatic chat-handler "
            "selection cannot be reused for prompt tokenization."
        )

    try:
        parameters = inspect.signature(bound_method).parameters
    except (TypeError, ValueError):
        try:
            parameters = inspect.signature(unbound_method).parameters
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Cannot inspect llama-cpp-python's create_chat_completion method."
            ) from exc

    accepts_extra = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    call_kwargs: dict[str, Any] = {"messages": messages}
    if "stream" in parameters or accepts_extra:
        call_kwargs["stream"] = False

    optional_arguments = {
        "tools": tools,
        "tool_choice": tool_choice,
        "parallel_tool_calls": parallel_tool_calls,
    }
    for name, value in optional_arguments.items():
        if value is None:
            continue
        if name in parameters or accepts_extra:
            call_kwargs[name] = value
        else:
            raise RuntimeError(
                f"The installed llama-cpp-python create_chat_completion method "
                f"does not support '{name}'; exact prompt tokenization cannot "
                "safely mirror generation."
            )

    try:
        # Calling the unbound public method is important: it performs exactly
        # the same metadata/chat-format handler selection as normal generation.
        unbound_method(proxy, **call_kwargs)
    except _ChatPromptCaptured as captured:
        return captured.result
    raise RuntimeError(
        "llama-cpp-python's selected chat handler did not call create_completion "
        "with a formatted prompt, so exact pre-generation token counting is "
        "unavailable for this handler."
    )


def validate_embedded_chat_template(model: Llama) -> set[str]:
    """Validate the embedded GGUF template through the selected chat handler."""
    metadata = getattr(model, "metadata", None)
    if not isinstance(metadata, dict):
        raise RuntimeError(
            "This llama-cpp-python build does not expose GGUF metadata. "
            "An embedded tokenizer.chat_template is required; no fallback is allowed."
        )

    template = metadata.get("tokenizer.chat_template")
    if not isinstance(template, str) or not template.strip():
        raise RuntimeError(
            "The GGUF does not contain an accessible tokenizer.chat_template. "
            "This application requires the embedded template and will not use "
            "a hardcoded or default chat format."
        )

    try:
        captured = _render_chat_prompt_with_handler(
            model,
            [
                {"role": "system", "content": ""},
                {"role": "user", "content": "Context-budget validation."},
            ],
        )
        prompt = captured.prompt
        if isinstance(prompt, str):
            model.tokenize(
                prompt.encode("utf-8"),
                add_bos=bool(captured.completion_options.get("add_bos", True)),
                special=bool(captured.completion_options.get("special", True)),
            )
        elif isinstance(prompt, (list, tuple)) and all(
            isinstance(token, int) for token in prompt
        ):
            # Some multimodal handlers prepare token IDs directly instead of
            # returning a textual prompt. The selected handler has already
            # performed its own prompt preparation in this case.
            if not prompt:
                raise ValueError("The selected chat handler produced an empty token prompt.")
        else:
            raise TypeError(
                "The selected chat handler returned an unsupported prompt type: "
                f"{type(prompt).__name__}."
            )
    except Exception as exc:
        raise RuntimeError(
            "The embedded GGUF chat template cannot be rendered and tokenized "
            f"through llama-cpp-python's selected chat handler: {type(exc).__name__}: {exc}"
        ) from exc

    print("Chat template: GGUF embedded tokenizer.chat_template")
    print("Template application: llama-cpp-python create_chat_completion handler selection")
    print("Context budgeting: selected handler + loaded model tokenizer")

    try:
        parameters = set(inspect.signature(model.create_chat_completion).parameters)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "Cannot inspect create_chat_completion(); generation controls "
            "cannot be verified."
        ) from exc

    if "reasoning_budget" in parameters:
        print(
            "Thinking control: native reasoning_budget "
            "(0 = OFF, -1 = unlimited); applied to every generation request."
        )
    else:
        print(
            "Thinking control: unavailable; this binding does not expose "
            "reasoning_budget."
        )
    return parameters
