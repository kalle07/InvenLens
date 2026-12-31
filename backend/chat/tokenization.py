"""Selected llama-cpp-python chat-handler token counting and budget helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .templates import _render_chat_prompt_with_handler

if TYPE_CHECKING:
    from llama_cpp import Llama


def build_reasoning_options(
    supported_parameters: set[str],
    enable_thinking: bool,
) -> dict[str, object]:
    """Build native reasoning arguments afresh for every generation request."""
    if "reasoning_budget" not in supported_parameters:
        return {}

    candidates: dict[str, object] = {
        "reasoning_budget": -1 if enable_thinking else 0,
        "reasoning_start": "<think>",
        "reasoning_end": "</think>",
        "reasoning_start_in_prompt": True,
    }
    return {
        name: value
        for name, value in candidates.items()
        if name in supported_parameters
    }


def count_tokens(model: Llama, text: str, add_bos: bool = False) -> int:
    """Count text with the loaded model tokenizer."""
    return len(
        model.tokenize(
            text.encode("utf-8"),
            add_bos=add_bos,
            special=True,
        )
    )


def count_chat_prompt_tokens(
    model: Llama,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
    reasoning_prefix: str | None = None,
) -> int:
    """Count the prompt produced by the model's selected chat handler.

    The model's public ``create_chat_completion`` method selects the same
    metadata/chat-format handler used during generation. Its completion call is
    intercepted before generation, then the resulting prompt is tokenized with
    the model tokenizer and the handler's ``add_bos``/``special`` options.
    """
    metadata = getattr(model, "metadata", None)
    template = metadata.get("tokenizer.chat_template") if isinstance(metadata, dict) else None
    if not isinstance(template, str) or not template.strip():
        raise RuntimeError("The loaded model has no accessible embedded chat template.")

    try:
        captured = _render_chat_prompt_with_handler(
            model,
            messages,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
        )
        prompt = captured.prompt
        options = captured.completion_options
        add_bos = bool(options.get("add_bos", True))
        special = bool(options.get("special", True))

        suffix = options.get("suffix")
        if isinstance(prompt, str):
            rendered = prompt + (suffix if isinstance(suffix, str) else "")
            rendered += reasoning_prefix or ""
            return len(
                model.tokenize(
                    rendered.encode("utf-8"),
                    add_bos=add_bos,
                    special=special,
                )
            )
        if isinstance(prompt, (list, tuple)) and all(
            isinstance(token, int) for token in prompt
        ):
            token_count = len(prompt)
            if isinstance(suffix, (list, tuple)) and all(
                isinstance(token, int) for token in suffix
            ):
                token_count += len(suffix)
            elif isinstance(suffix, str) and suffix:
                token_count += len(
                    model.tokenize(
                        suffix.encode("utf-8"),
                        add_bos=False,
                        special=special,
                    )
                )
            if reasoning_prefix:
                token_count += len(
                    model.tokenize(
                        reasoning_prefix.encode("utf-8"),
                        add_bos=False,
                        special=special,
                    )
                )
            return token_count
        raise TypeError(
            "The selected chat handler returned an unsupported prompt type: "
            f"{type(prompt).__name__}."
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not render the chat prompt through llama-cpp-python's selected "
            f"chat handler: {type(exc).__name__}: {exc}"
        ) from exc


def fit_generation_tokens(
    context_size: int,
    prompt_tokens: int,
    requested_tokens: int,
) -> int:
    """Fit generation into the remaining context without altering messages."""
    if context_size <= 0:
        raise ValueError("The active model context size is unavailable.")
    available = int(context_size) - int(prompt_tokens)
    if available <= 0:
        raise ValueError(
            f"The complete conversation requires {prompt_tokens:,} prompt tokens, "
            f"but the model context is {context_size:,}. No output space remains. "
            "The conversation was not shortened or modified."
        )
    return min(max(1, int(requested_tokens)), available)
