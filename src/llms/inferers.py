import anthropic

# defaults to os.environ.get("ANTHROPIC_API_KEY")
client = anthropic.Anthropic()


def infer(query: str, context: list[str], model: str = "claude-sonnet-4-5") -> str:
    # https://docs.claude.com/en/docs/about-claude/models/choosing-a-model
    message = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[
            {"role": "user", "content": query.strip()},
            {"role": "assistant", "content": context.strip()},
        ],
    )
    return (message.content, message.usage.input_tokens, message.usage.output_tokens)
