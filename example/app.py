"""A tiny RAG app to test against. Replace with your own answer() function."""
import re

import llmobs

DOCS = {
    "db-pool": "Database timeouts: the connection pool is exhausted. Raise pool_size and close idle sessions.",
    "disk-full": "Disk full alerts: log rotation is off. Enable logrotate and purge files in /var/log.",
    "cert": "TLS handshake failures: the certificate expired. Renew it with certbot and reload nginx.",
    "oom": "Pod restarts with OOMKilled: memory limit is too low. Raise resources.limits.memory.",
}


def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def retrieve(question, k=2):
    scored = [{"id": i, "score": len(words(question) & words(t)), "text": t} for i, t in DOCS.items()]
    return sorted(scored, key=lambda d: -d["score"])[:k]


def answer(question, model, prompt, prompt_version):
    docs = retrieve(question)
    system = prompt.replace("{context}", "\n".join(d["text"] for d in docs))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    return llmobs.llm(messages, model, retrieval=docs, prompt_version=prompt_version)
