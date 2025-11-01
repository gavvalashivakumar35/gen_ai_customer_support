# llm_client.py - OpenAI wrapper (uses config/keys.py if present or environment OPENAI_API_KEY)
import os
try:
    from config.keys import OPENAI_API_KEY as CONFIG_KEY
except Exception:
    CONFIG_KEY = None
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY') or CONFIG_KEY
def call_llm(prompt, max_tokens=256, temperature=0.2):
    if OPENAI_API_KEY:
        try:
            import openai
            openai.api_key = OPENAI_API_KEY
            resp = openai.ChatCompletion.create(
                model='gpt-4o-mini' if False else 'gpt-4o',
                messages=[{'role':'user','content':prompt}],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return resp['choices'][0]['message']['content']
        except Exception as e:
            return f'LLM call failed: {e}'
    # offline fallback
    return 'FALLBACK ANSWER: ' + (prompt.replace('\n',' ')[:400] + '...')