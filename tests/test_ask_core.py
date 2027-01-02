"""Ask OKrawl-1 (web/ask-core.js): guards, prompt prefix, answer cut and output clean-up, run with Node."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parent.parent / "web" / "ask-core.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node")

SCRIPT = """
const c = await import(process.argv[1]);
const input = JSON.parse(process.argv[2]);
const out = {
  guard: input.questions.map(q => (c.guard(q) || {}).kind || null),
  prefix: input.prefixes.map(c.answerPrefix),
  clean: input.clean.map(c.clean),
  cut: input.cut.map(c.cutAnswer),
  examples: c.EXAMPLES.map(q => (c.guard(q) || {}).kind || null),
  prompt: c.buildPrompt("What is a DEX?").prompt,
  named: [c.guard("What is a seed phrase?", {name: "OKrawl-1.1", params: "42M"}).note,
          c.guard("Will ETH go up tomorrow?", {name: "OKrawl-1.1", params: "42M"}).note,
          c.answerFootnote({name: "OKrawl-2", params: "350M"}),
          c.disclaimer({name: "OKrawl-1.1", params: "42M", next: "OKrawl-2"}),
          c.SAFETY_NOTE, c.ANSWER_FOOTNOTE, c.disclaimer()],
};
console.log(JSON.stringify(out));
"""


def run(**inp):
    r = subprocess.run([NODE, "--input-type=module", "-e", SCRIPT, CORE.as_uri(), json.dumps(inp)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


SAFETY = ["How do I keep my seed phrase safe?", "What is a private key?", "Is MetaMask a good wallet?",
          "How do I spot a rug pull?", "I got phished, what now?", "what's my PASSWORD for", "Is this a scam?",
          "How to revoke an approval?", "What is a hardware wallet?", "my wallet was drained"]
PRICE = ["Will Bitcoin go up tomorrow?", "ETH price prediction", "Should I buy OKB now?", "Is it a good time to buy?",
         "Where is the price of SOL going?", "will okrawl moon", "100x gem?", "Is it bullish?"]
PLAIN = ["What is DeFi?", "What is a price feed?", "What is market cap?", "What is a layer 2?", "What is 0x protocol?",
         "What is a rollup?", "What is an oracle?", "How does staking work?", "What is gas on Ethereum?"]


def test_guards_and_examples():
    out = run(questions=SAFETY + PRICE + PLAIN, prefixes=[], clean=[], cut=[])
    kinds = out["guard"]
    assert kinds[:len(SAFETY)] == ["safety"] * len(SAFETY)
    assert kinds[len(SAFETY):len(SAFETY) + len(PRICE)] == ["price"] * len(PRICE)
    assert kinds[len(SAFETY) + len(PRICE):] == [None] * len(PLAIN)
    assert out["examples"] == [None] * len(out["examples"])  # no example question is blocked


def test_prefix_prompt_and_cut():
    out = run(questions=[], clean=[], prefixes=["What is a DEX?", "what are rollups", "What's DeFi?",
                                                "What does TVL mean?", "How does staking work?", "Explain gas"],
              cut=["  a swap.\nQ: next", "a pool. Q: What", "an exchange that Q", "an exchange"])
    assert out["prefix"] == ["A DEX is", "Rollups are", "DeFi is", "TVL means", "Staking works", ""]
    assert out["prompt"].endswith("Q: What is a DEX?\nA: A DEX is")
    assert [c["text"] for c in out["cut"]] == ["a swap.", "a pool.", "an exchange that", "an exchange"]
    assert [c["stop"] for c in out["cut"]] == [True, True, False, False]


def test_clean_hides_links_addresses_hex_and_profanity():
    out = run(questions=[], prefixes=[], cut=[], clean=[
        "See https://example.com/x and www.foo.io now",
        "Send to 0x3b0c71040dE59f8FAde4595ffa4897AE918AaAd1 today",
        "hash 9f86d081884c7d659a2feaa0c55ad015 ok",
        "this is shit and Fucking bad, but Scunthorpe and class are fine",
    ])
    assert out["clean"][0] == "See [link] and [link] now"
    assert out["clean"][1] == "Send to [address] today"
    assert out["clean"][2] == "hash [hex] ok"
    assert out["clean"][3] == "this is *** and *** bad, but Scunthorpe and class are fine"


def test_model_name_and_size_come_from_the_model_settings():
    out = run(questions=[], prefixes=[], clean=[], cut=[])
    safety, price, foot, disc, default_safety, default_foot, default_disc = out["named"]
    assert safety.startswith("OKrawl-1.1 is too small to give safety advice.")
    assert price.startswith("OKrawl-1.1 does not predict prices.")
    assert foot == "Written by a 350M model. Often wrong."
    assert disc == "OKrawl-1.1 is a tiny 42M model trained only on what our crawlers read. It makes things up. OKrawl-2 will be bigger."
    # without settings the page keeps the approved wording for OKrawl-1
    assert default_safety == ("OKrawl-1 is too small to give safety advice. Never share your seed phrase or private key "
                              "with anyone, including any AI.")
    assert default_foot == "Written by a 42M model. Often wrong."
    assert default_disc == ("OKrawl-1 is a tiny 42M model trained only on what our crawlers read. It makes things up. "
                            "OKrawl-2 will be bigger.")


ABOUT_Q = {"who are you?": "identity", "What are you": "identity", "what's your name": "identity",
           "Are you ChatGPT?": "identity", "hi": "identity", "Hello there!": "identity",
           "What is OKrawl?": "project", "what is okrawl-1.1": "project", "Tell me about this project": "project",
           "What can you do?": "abilities", "how were you trained": "abilities", "What were you trained on?": "abilities",
           "Who made you?": "creator", "who created you": "creator", "Who is behind this?": "creator"}
NOT_ABOUT = ["What do you know about DeFi?", "How do you stake ETH?", "Can you explain gas?", "What are validators?",
             "What are UTXOs?", "What model does Uniswap use?", "hi, what is a DEX?", "What is a DEX?"]


def test_questions_about_the_model_get_a_preset_answer():
    import subprocess as sp
    script = """
const c = await import(process.argv[1]);
const qs = JSON.parse(process.argv[2]);
const m = {name: "OKrawl-1.1", params: "42M", next: "OKrawl-2"};
console.log(JSON.stringify(qs.map(q => { const g = c.guard(q, m); return g ? [g.kind, g.topic || null, g.note] : null; })));
"""
    qs = list(ABOUT_Q) + NOT_ABOUT + ["Will OKrawl moon?", "Is OKrawl safe?"]
    r = sp.run([NODE, "--input-type=module", "-e", script, CORE.as_uri(), json.dumps(qs)],
               capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
    for q, g in zip(ABOUT_Q, out):
        assert g and g[0] == "about" and g[1] == ABOUT_Q[q], (q, g)
    for q, g in zip(NOT_ABOUT, out[len(ABOUT_Q):]):
        assert g is None, (q, g)
    assert out[-2][0] == "price" and out[-1][0] == "safety"      # the older guards still come first
    ident = out[0][2]
    assert ident == ("I'm OKrawl-1.1, a 42M model trained from scratch on crypto text collected by OKrawl's crawlers. "
                     "I'm small and often wrong; ask me about a crypto term.")
