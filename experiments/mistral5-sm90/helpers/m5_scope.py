"""An allowlisted, token-exact shared prefix; all other blocks are private."""
from array import array
import base64
import hashlib
import re


def fingerprint(tokens):
    raw = array('i', tokens)
    assert raw.itemsize == 4
    return base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip('=')


def scoped_keys(request, start, end):
    salt = request.cache_salt
    if not salt:
        return []
    if not salt.startswith('m5.'):
        return [('cache_salt', salt)] if start == 0 else []
    # An invalid scope must never turn into an unsalted hit.
    fields = salt.split('.')
    if len(fields) != 5:
        raise ValueError('invalid scope')
    _, owner, share, length, digest = fields
    limit = int(length)
    if not owner or not share or not 0 < limit <= 1048576:
        raise ValueError('invalid scope bounds')
    # `end` includes any draft lookahead. The hash chain binds every later
    # block to its parent, so at most one prefix check per request is needed.
    if start == 0:
        ids = request.all_token_ids
        if (end <= limit and len(ids) >= limit and not request.mm_features
                and request.prompt_embeds is None and request.lora_request is None
                and fingerprint(ids[:limit]) == digest):
            return [('cache_salt', 'shared:' + share + ':' + digest)]
        return [('cache_salt', 'private:' + owner)]
    if end > limit:
        return [('cache_salt', 'private:' + owner)]
    return []
