"""Synthetic data generator for the Name That LLM baseline.

Mirrors the official competition schema exactly:
  train.csv: id, prompt_id, text, model   (2,700 rows = 150 prompts x 18 models)
  test.csv:  id, text                     (360 rows = 20 held-out prompts x 18 models)

Each of the 18 models has a distinct stylistic fingerprint (openers, connectives,
hedges, punctuation habits, sentence-length profile, signature phrases) layered
over shared per-topic body content, so the task is learnable but not trivial --
the same structure as the real competition, where prompts in test never appear
in train (prompt-disjoint split).

This data exists ONLY to validate the pipeline end-to-end. Real training must
use the official train.csv after accepting the competition rules on Kaggle.
"""

import random

MODELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3", "glm-5.3-flash",
    "kimi-k3",
]

# Per-model style fingerprint: (openers, connectives, hedges, closers, signature)
STYLE = {
    "gpt-5.5": (["Certainly.", "Of course.", "Here's the thing:"],
                ["moreover", "in addition", "furthermore"],
                ["likely", "probably"], ["In short, that's the picture."],
                ["it's worth noting that"]),
    "gpt-5.6-luna": (["Great question!", "Let's unpack this."],
                     ["first", "next", "finally"],
                     ["generally", "typically"], ["Hope that helps clarify things!"],
                     ["think of it this way"]),
    "gpt-5.6-sol": (["Absolutely.", "Let's dive in."],
                    ["to begin with", "moving on", "in turn"],
                    ["arguably", "in most cases"], ["That's the gist of it."],
                    ["at the end of the day"]),
    "gpt-5.6-terra": (["Sure thing.", "Here's how I'd put it:"],
                      ["for instance", "as an example", "concretely"],
                      ["roughly", "more or less"], ["So, that's the long and short of it."],
                      ["in practice"]),
    "gpt-6-astra": (["Excellent question.", "Let's break this down systematically."],
                    ["firstly", "secondly", "crucially"],
                    ["in principle", "in essence"], ["To sum up: the core idea is simple, the details are rich."],
                    ["the key insight is"]),
    "gemini-3.1-pro-preview": (["Let's explore this in depth.", "This is a fascinating topic."],
                              ["consider", "note that", "importantly"],
                              ["in many cases", "often"], ["In conclusion, the evidence points to a nuanced picture."],
                              ["it's important to understand that"]),
    "gemini-3.6-flash": (["Here's a quick rundown.", "Short answer:"],
                        ["plus", "also", "and"],
                        ["usually", "mostly"], ["That's the quick version!"],
                        ["bottom line:"]),
    "gemini-3.7-flash": (["Here's the concise version.", "Let me lay this out."],
                        ["meanwhile", "similarly", "likewise"],
                        ["tend to", "can"], ["And that's the essentials."],
                        ["in other words"]),
    "gemini-3.8-flash": (["Great question — here's the rundown.", "Here's how it works:"],
                        ["that said", "on top of that", "beyond that"],
                        ["typically", "in general"], ["Wrapping up: that's the core of it."],
                        ["the upshot is"]),
    "claude-fable-5": (["What a wonderful question to sit with.", "Let me tell you a story about this."],
                       ["meanwhile", "all the while", "in the end"],
                       ["perhaps", "maybe"], ["And so the story continues, as stories do."],
                       ["there's something quietly remarkable about"]),
    "claude-opus-4-6": (["This is a rich question, and it deserves a careful answer.", "Let's think through this carefully."],
                        ["on the one hand", "on the other hand", "nevertheless"],
                        ["arguably", "one might say"], ["In the end, the honest answer is more nuanced than any slogan."],
                        ["it's worth pausing to consider"]),
    "claude-opus-4-8": (["There's a lot to unpack here.", "Let's approach this thoughtfully."],
                        ["that said", "at the same time", "still"],
                        ["in some sense", "to a degree"], ["So the picture that emerges is layered, not simple."],
                        ["a helpful way to frame it is"]),
    "claude-opus-5": (["Let me work through this step by step.", "This question touches on something deep."],
                      ["first", "second", "crucially"],
                      ["plausibly", "in principle"], ["The throughline, if there is one, is balance."],
                      ["what matters most here is"]),
    "claude-sonnet-5": (["Happy to dig into this.", "Here's my take:"],
                       ["for example", "in practice", "in effect"],
                       ["often", "usually"], ["Hope that's useful — happy to go deeper on any part."],
                       ["the practical upshot is"]),
    "qwen3.8-max": (["Below is a detailed explanation.", "Let's analyze this systematically."],
                    ["firstly", "secondly", "thirdly"],
                    ["generally speaking", "in most scenarios"], ["In summary, the above analysis covers the main points."],
                    ["it should be noted that"]),
    "glm-5.3": (["This is an interesting problem.", "Let's examine the key aspects."],
                ["in addition", "furthermore", "moreover"],
                ["generally", "typically"], ["Overall, this captures the essential picture."],
                ["from this perspective"]),
    "glm-5.3-flash": (["Quick overview:", "Here's the key idea:"],
                      ["also", "plus", "then"],
                      ["usually", "often"], ["That's the main idea in a nutshell."],
                      ["put simply"]),
    "kimi-k3": (["Let's take this apart piece by piece.", "Good question — let's think it through."],
                ["to start", "then", "after that"],
                ["in many ways", "more often than not"], ["And that's the whole story, more or less."],
                ["if you look closely"]),
}

TOPICS = {
    "philosophy": [
        "What does it mean for an action to be truly free?",
        "Is consciousness an emergent property of matter?",
        "Can moral truths exist without a moral lawgiver?",
        "What is the relationship between language and thought?",
        "Does personal identity survive radical change over time?",
    ],
    "physics": [
        "Why does time seem to flow in only one direction?",
        "What happens to information that falls into a black hole?",
        "How does quantum entanglement challenge our ideas of locality?",
        "Why is the speed of light the same for all observers?",
        "What is dark matter, and how do we know it exists?",
    ],
    "mathematics": [
        "Why are prime numbers so central to modern cryptography?",
        "What does it mean for a mathematical statement to be undecidable?",
        "How did calculus change our understanding of motion?",
        "Why is the concept of infinity so difficult to pin down?",
        "What makes a mathematical proof beautiful?",
    ],
    "biology": [
        "How did complex life evolve from single cells?",
        "What role do viruses play in the evolution of their hosts?",
        "Why do some species cooperate instead of competing?",
        "How does the immune system distinguish self from non-self?",
        "What drives the incredible diversity of life on Earth?",
    ],
    "computer science": [
        "What makes a sorting algorithm efficient in practice?",
        "How do neural networks learn from data?",
        "Why is the halting problem impossible to solve in general?",
        "What is the difference between encryption and hashing?",
        "How does a distributed system reach agreement?",
    ],
    "creative prose": [
        "Describe a city where it rains upward.",
        "Write about a lighthouse keeper who finds a door that was never there.",
        "Tell the story of a map that rewrites itself each night.",
        "Describe the last library on Earth.",
        "Write about a musician who can hear colours.",
    ],
}

BODY_SENTENCES = {
    "philosophy": [
        "Philosophers have debated this question for centuries, and the debate itself reveals something about how we reason.",
        "The answer depends heavily on what we mean by the key terms, which are rarely as clear as they first seem.",
        "One influential tradition treats the question as a confusion to be dissolved rather than a puzzle to be solved.",
        "Consider a thought experiment: imagine two worlds identical in every physical respect but different in the respect at issue.",
        "If the difference makes no observable difference, some argue, it may not be a real difference at all.",
        "Yet our intuitions resist that conclusion, and intuitions have a stubborn way of surviving philosophical argument.",
        "Modern work in cognitive science has added new evidence, though it rarely settles the matter outright.",
        "What remains is a tension between our everyday picture of the world and the picture our best theories suggest.",
    ],
    "physics": [
        "The phenomenon follows directly from the equations, but the equations themselves raise deeper questions.",
        "Experiments over the past century have confirmed the prediction again and again, to astonishing precision.",
        "The key is to think in terms of fields and symmetries rather than little billiard balls bouncing around.",
        "At everyday scales the effect is far too small to notice, which is why it took so long to discover.",
        "Several competing interpretations agree on the numbers but disagree wildly on what the numbers mean.",
        "The mathematics is elegant, but elegance is not evidence, and physicists are rightly suspicious of beauty alone.",
        "Recent observations have narrowed the range of viable theories considerably, though the core mystery remains.",
        "Understanding this requires letting go of intuitions built for a world of medium-sized objects moving slowly.",
    ],
    "mathematics": [
        "The proof is short once you see the trick, but finding the trick took mathematicians decades.",
        "This idea connects two areas that once seemed entirely unrelated, which is often where the deepest progress happens.",
        "The definition looks technical, but it captures an intuition that goes back to the ancient Greeks.",
        "Working through a small example by hand usually makes the general pattern obvious.",
        "The result is surprising at first glance, yet inevitable once the structure is clear.",
        "Mathematicians care about this because it draws a sharp line between what can be computed and what cannot.",
        "The history of the problem is itself instructive: each failed attempt revealed a new piece of the puzzle.",
        "What looks like an abstract curiosity often turns out to underpin a practical technology years later.",
    ],
    "biology": [
        "The evidence comes from fossils, genetics, and direct observation of evolution happening in the laboratory.",
        "Natural selection acts on variation, and variation is generated constantly by mutation and recombination.",
        "The same underlying mechanism produces both exquisite adaptation and baffling inefficiency.",
        "Comparative studies across species reveal patterns that no single organism could show on its own.",
        "What looks like design is usually the accumulated result of countless small changes over deep time.",
        "The system is robust precisely because it is redundant: many parts can fail without the whole collapsing.",
        "Recent sequencing work has rewritten parts of the family tree that textbooks treated as settled.",
        "Understanding this process changes how we think about disease, conservation, and our own place in nature.",
    ],
    "computer science": [
        "The naive approach works fine on small inputs but collapses as the input grows.",
        "The trick is to trade a little extra memory for a large saving in time, or vice versa.",
        "In practice, the constant factors matter as much as the asymptotic complexity.",
        "This idea underlies systems used by billions of people every day, though almost none of them know it.",
        "The proof of correctness is subtle, and subtle bugs in this area have caused real-world failures.",
        "Modern implementations add layers of optimisation that the original paper never imagined.",
        "The trade-off is fundamental: you cannot have all three desirable properties at once.",
        "Once you understand the abstraction, a whole family of problems becomes the same problem in disguise.",
    ],
    "creative prose": [
        "She had walked this street a thousand times, but tonight it looked back at her.",
        "The air smelled of rain and old paper, and somewhere a clock was striking thirteen.",
        "He kept the thing in a drawer lined with velvet, and never once opened it after dark.",
        "The town had a way of keeping secrets, and the secret it kept best was its own beginning.",
        "It began, as these things often do, with a small kindness that nobody noticed.",
        "By morning the world had rearranged itself, quietly, the way furniture moves in a house where someone is sleepwalking.",
        "She understood then that some doors only open once, and only for the person who is not looking for them.",
        "The last page was blank, which was either a promise or a warning, and she could not tell which.",
    ],
}


def make_passage(rng, topic, model):
    openers, connectives, hedges, closers, signature = STYLE[model]
    pool = BODY_SENTENCES[topic]
    n_body = rng.randint(3, 6)
    body = rng.sample(pool, n_body)
    parts = [rng.choice(openers)]
    for i, sent in enumerate(body):
        s = sent
        if rng.random() < 0.45:
            s = rng.choice(connectives).capitalize() + ", " + s[0].lower() + s[1:]
        if rng.random() < 0.35:
            s = s[:-1] + ", " + rng.choice(hedges) + s[-1:]
        if rng.random() < 0.25:
            s = s.replace("the ", "the " + rng.choice(signature).split()[0] + " ", 1) if False else s
        parts.append(s)
    if rng.random() < 0.6:
        sig = rng.choice(signature)
        parts.append(sig[0].upper() + sig[1:] + " the details reward a closer look.")
    parts.append(rng.choice(closers))
    text = " ".join(parts)
    # Keep within the competition's 40-250 word range.
    words = text.split()
    while len(words) < 40:
        extra = rng.choice(pool)
        text += " " + extra
        words = text.split()
    if len(words) > 250:
        text = " ".join(words[:250])
    return text


def build(seed=42):
    rng = random.Random(seed)
    prompts = []
    for topic, qs in TOPICS.items():
        for i, q in enumerate(qs):
            prompts.append((f"p_{topic}_{i:02d}", topic, q))
    # 150 prompts: 6 topics x 5 questions x 5 paraphrase variants
    all_prompts = []
    for pid, topic, q in prompts:
        for v in range(5):
            all_prompts.append((f"{pid}_v{v}", topic, q))
    assert len(all_prompts) == 150

    train_rows, test_rows = [], []
    test_prompts = set()
    for idx, (pid, topic, q) in enumerate(all_prompts):
        if idx >= 130:  # last 20 prompts are held out as test prompts
            test_prompts.add(pid)
    for pid, topic, q in all_prompts:
        for m in MODELS:
            text = make_passage(rng, topic, m)
            if pid in test_prompts:
                test_rows.append({"id": f"t_{pid}_{m}", "text": text})
            else:
                train_rows.append({
                    "id": f"tr_{pid}_{m}",
                    "prompt_id": pid,
                    "text": text,
                    "model": m,
                })
    return train_rows, test_rows


if __name__ == "__main__":
    import csv, os
    here = os.path.dirname(os.path.abspath(__file__))
    train_rows, test_rows = build()
    with open(os.path.join(here, "data", "train.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "prompt_id", "text", "model"])
        w.writeheader()
        w.writerows(train_rows)
    with open(os.path.join(here, "data", "test.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text"])
        w.writeheader()
        w.writerows(test_rows)
    print(f"train: {len(train_rows)} rows, {len(set(r['prompt_id'] for r in train_rows))} prompts")
    print(f"test:  {len(test_rows)} rows, 20 held-out prompts")
    import statistics
    wl = [len(r["text"].split()) for r in train_rows]
    print(f"word count: min {min(wl)}, mean {statistics.mean(wl):.1f}, max {max(wl)}")
