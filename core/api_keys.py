import secrets

def generate_api_key():
    """
    Generate secure random API Key
    """
    return secrets.token_urlsafe(32)
