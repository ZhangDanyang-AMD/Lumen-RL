"""Pure validation for one native MXFP4 generation logprob sample."""
import hashlib
import math


def token_sha256(tokens):
    digest = hashlib.sha256()
    for token in tokens:
        if type(token) is not int or not 0 <= token <= 0xFFFFFFFF:
            raise ValueError('token IDs must be unsigned 32-bit integers')
        digest.update(token.to_bytes(4, 'little'))
    return digest.hexdigest()


def validated_generation(output, prompt, *, vocab_size, eos_id):
    if not isinstance(output, dict) or output.get('prompt_token_ids') != prompt:
        raise ValueError('generation returned a changed prompt identity')
    tokens, logprobs = output.get('token_ids'), output.get('logprobs')
    if not isinstance(tokens, list) or not 1 <= len(tokens) <= 256:
        raise ValueError('generation must contain 1 to 256 response tokens')
    if any(type(t) is not int or not 0 <= t < vocab_size for t in tokens):
        raise ValueError('response ID is invalid for the model vocabulary')
    if not isinstance(logprobs, list) or len(logprobs) != len(tokens):
        raise ValueError('chosen-token logprob count does not match response IDs')
    if any(type(p) not in (int, float) or not math.isfinite(p) for p in logprobs):
        raise ValueError('chosen-token logprobs must all be finite')
    if eos_id in tokens[:-1]:
        raise ValueError('generation continued after EOS under natural EOS policy')
    if tokens[-1] != eos_id and len(tokens) != 256:
        raise ValueError('short generation has neither EOS nor the length cap')
    return {'response_token_ids': tokens[:], 'generation_logprobs': [float(x) for x in logprobs],
            'response_token_ids_sha256': token_sha256(tokens),
            'prompt_token_ids_sha256': token_sha256(prompt),
            'stop_reason': 'eos' if tokens[-1] == eos_id else 'length_cap'}
