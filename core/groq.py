from groq import Groq

class GroqService:
    def __init__(self, model: str, api_key: str):
        self.client = Groq(api_key=api_key)
        self.model = model
        self.last_response = None

    def add_user_message(self, messages: list, message):
        # Extract just the content from the message
        if hasattr(message, 'content'):
            content = message.content
        elif hasattr(message, 'get'):
            content = message.get("content", "")
        else:
            content = str(message)
            
        user_message = {
            "role": "user",
            "content": content,
        }
        messages.append(user_message)

    def add_assistant_message(self, messages: list, message):
        # Extract just the content from the message
        if hasattr(message, 'content'):
            content = message.content
        elif hasattr(message, 'get'):
            content = message.get("content", "")
        else:
            content = str(message)
            
        assistant_message = {
            "role": "assistant",
            "content": content,
        }
        messages.append(assistant_message)

    def text_from_message(self, message):
        """
        Groq returns OpenAI-style dict: response.choices[0].message
        We only need the content string.
        """
        if isinstance(message, str):
            return message
        elif hasattr(message, 'get'):
            content = message.get("content", "")
            return content if content is not None else ""
        elif hasattr(message, 'content'):
            content = message.content
            return content if content is not None else ""
        else:
            return str(message)

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=None,
        tools=None,
        thinking=False,        # not supported in Groq, just ignored
        thinking_budget=1024,  # ignored
    ):
        params = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 8000,
        }

        if stop_sequences:
            params["stop"] = stop_sequences

        if system:
            # Groq follows OpenAI format → add system role manually
            messages.insert(0, {"role": "system", "content": system})

        if tools:
            params["tools"] = tools

        # Note: Groq client is sync (not async like Anthropic wrapper could be)
        response = self.client.chat.completions.create(**params)
        
        # Store the full response for tool_calls access
        self.last_response = response

        # Return the message with tool_calls attached if present
        message = response.choices[0].message
        if hasattr(response.choices[0], 'tool_calls') and response.choices[0].tool_calls:
            message.tool_calls = response.choices[0].tool_calls
        
        return message
