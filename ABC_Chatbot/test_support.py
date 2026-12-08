"""Offline transport fixture only. Never imported by the running chatbot."""
import io
import json
import uuid

def fake_groq(request, timeout=8):
    body = json.loads(request.data)
    state = json.loads(body['messages'][1]['content'])
    available = state['available_fields']
    key = 'Net_salary' if state['known_answers'].get('LTV', 0) >= 85 and 'Net_salary' in available else next(iter(available))
    if 0 < state['known_answers'].get('LTV', 0) < 85 and 'Product_Code' in available:
        key = 'Product_Code'
    context = state.get('context_to_acknowledge')
    prefix = f"Thank you for sharing {context['display']}. " if context else ''
    text = prefix + f"Could you provide your {available[key]['meaning']}?"
    response = {'id': 'chatcmpl-test_' + uuid.uuid4().hex, 'choices': [
        {'finish_reason': 'stop', 'message': {'role': 'assistant',
         'content': json.dumps({'field': key, 'text': text})}}]}
    return io.BytesIO(json.dumps(response).encode())
