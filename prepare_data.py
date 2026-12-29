"""Download the three datasets and write data/<task>/train.jsonl and eval.jsonl.

Needs internet and only the Python standard library:   python3 prepare_data.py
"""
import csv
import hashlib
import io
import json
import os
import random
import urllib.request

GH = "https://raw.githubusercontent.com/"
BANKING = GH + "PolyAI-LDN/task-specific-datasets/master/banking_data/"
DIALOG = GH + "cylnlp/dialogsum/main/DialogSum_Data/dialogsum."
SQL = "https://huggingface.co/datasets/b-mc2/sql-create-context/resolve/main/sql_create_context_v4.json"


def get(url):
    print("  downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=120).read().decode("utf-8")


def write(task, train, held_out, n_eval=500):
    rng = random.Random(0)
    rng.shuffle(train)
    rng.shuffle(held_out)
    os.makedirs("data/" + task, exist_ok=True)
    for name, rows in [("train", train), ("eval", held_out[:n_eval])]:
        with open("data/%s/%s.jsonl" % (task, name), "w", encoding="utf-8") as f:
            for prompt, answer in rows:
                f.write(json.dumps({"prompt": prompt, "answer": answer}, ensure_ascii=False) + "\n")
    print("%s: %d train, %d eval" % (task, len(train), min(n_eval, len(held_out))))


def intent():
    """Banking77: 77 kinds of customer message. The labels are in the prompt so the base model gets a fair try."""
    rows = {s: list(csv.DictReader(io.StringIO(get(BANKING + s + ".csv")))) for s in ("train", "test")}
    clean = lambda c: c.replace("_", " ").replace("?", "").lower()
    labels = sorted({clean(r["category"]) for r in rows["train"]})
    assert len(labels) == 77
    head = "Classify the customer message into exactly one of these categories:\n" + ", ".join(labels)
    make = lambda r: (head + "\n\nMessage: " + r["text"].strip() + "\n\nReply with the category name only.",
                      clean(r["category"]))
    write("intent", [make(r) for r in rows["train"]], [make(r) for r in rows["test"]])


def summary():
    """DialogSum: a conversation and a short summary."""
    make = lambda r: ("Summarize this conversation in one or two sentences.\n\n" + r["dialogue"].strip(),
                      r["summary"].strip())
    rows = {s: [make(json.loads(x)) for x in get(DIALOG + s + ".jsonl").splitlines() if x.strip()]
            for s in ("train", "dev")}
    write("summary", rows["train"], rows["dev"])


def sql():
    """Text to SQL. There is no official test split, so hold out whole table definitions:
    no schema in the eval set was ever seen in training."""
    train, held_out = [], []
    for r in json.loads(get(SQL)):
        row = ("Write one SQL query that answers the question, using only these tables.\n\n" + r["context"].strip() +
               "\n\nQuestion: " + r["question"].strip() + "\n\nReply with the SQL only.", r["answer"].strip())
        bucket = int(hashlib.md5(r["context"].encode()).hexdigest(), 16) % 100
        (held_out if bucket < 3 else train).append(row)
    write("sql", train, held_out)


if __name__ == "__main__":
    for task in (intent, summary, sql):
        task()
