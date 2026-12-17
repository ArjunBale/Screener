"""Keeps wishlist.json in the GitHub repo, so it survives app restarts."""
import base64, json
import requests

def _call(repo, token):
    return (f"https://api.github.com/repos/{repo}/contents/wishlist.json",
            {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})

def load(repo, token):
    url, head = _call(repo, token)
    r = requests.get(url, headers=head, timeout=30)
    if r.status_code == 404:
        return {}, None
    r.raise_for_status()
    return json.loads(base64.b64decode(r.json()["content"])), r.json()["sha"]

def save(repo, token, data, sha):
    url, head = _call(repo, token)
    body = {"message": "Update wishlist",
            "content": base64.b64encode(json.dumps(data, indent=1).encode()).decode()}
    if sha:
        body["sha"] = sha
    requests.put(url, headers=head, json=body, timeout=30).raise_for_status()
