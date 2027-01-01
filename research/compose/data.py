"""Deterministic evaluation data.

A context is an ordered list of records plus questions with known answers.
Everything is a function of (seed, kind, context number), so any row in the
results can be regenerated.

Record kinds, by how alike the records in one context are:
  unrelated  every record uses a different sentence and a different subject
  template   one sentence, a different person per record
  entity     one person, a different attribute per record (all 4-digit values)
  hard       the template sentence with full names, where every first name
             is shared by two records with different surnames, and a
             question that does not repeat the record's wording
"""

from __future__ import annotations

import random
import re

NAMES = """Asha Ravi Meera Kabir Farah Anil Bina Chetan Deepa Esha Gopal Hema Irfan Jaya Kiran
Lata Mohan Nisha Omkar Pooja Rohan Sunita Tarun Uma Varun Yash Zara Aditi Bhavna Chirag Divya
Ekta Faisal Gauri Harsh Indira Jatin Kavya Lokesh Manju Naveen Ojas Pallavi Qasim Rekha Sanjay
Tanvi Uday Vidya Wasim Yamini Zubin Amit Bharti Chandan Dinesh Eshan Fatima Girish Heena Ishaan
Juhi Kunal Leela Mahesh Neha Pankaj Radha Sameer Tara Umesh Veena Yogesh Zoya Akash Bela
Charu Dhruv Elina Firoz Geeta Hari Isha Jai Komal Lalit Madhu Nikhil Parul Rajat Sapna Tushar
Urvi Vivek Yuvan Zeenat Alok Bindu Cyrus Daya Eknath Falguni Gagan Hansa Imran Jhanvi Kamal
Lavanya Mukul Nandini Piyush Ritu Suresh Trisha Ujjwal Vani Yatin Zaheer Arjun Bhumi Chaitra
Dev Elsa Farhan Garima Hitesh Ila Jeevan Kriti Laksh Mitali Nakul Prerna Rishi Shreya Tejas
Usha Vikas Yashika Zain Abhay Bani Chhaya Darshan Eva Faiz Gitika Hriday Ivana Joel Kashvi
Lenin Mira Nitin Prachi Rahul Sonal Tanmay Urmila Vinay Yukta Zoheb Ankit Barkha Chinmay Disha
Emil Fiza Gaurav Himani Inder Jasmin Kartik Lipika Manav Noor Paras Rupal Sahil Tulsi Utkarsh
Vaani Yusuf Ziya Arnav Bhakti Chand Damini Edwin Freya Govind Harini Iqbal Janki Ketan Lajja
Milan Neeraj Payal Ronit Sejal Tanish Uttara Viren Yashoda Zarina Agastya Bansi Celina Dhara
Ehsan Fenil Gunjan Hemant Ishita Jagat Kalpana Luv Mayank Nirali Prem Rhea Sagar Tanuja
Ulhas Vrinda Yashpal Zenia""".split()
assert len(NAMES) == len(set(NAMES)) and len(NAMES) >= 224, (len(NAMES), len(set(NAMES)))

# names used only for made-up records, so a made-up subject can never be a
# real one
FRESH_NAMES = """Aarav Bhavesh Chitra Devika Eshwar Gayatri Harish Ishwar Jyoti Kailash Lakshmi
Manoj Nirmala Om Padma Raghav Sarita Trilok Upasana Vasudha Waheeda Yogita Zakir Ambika Baldev
Chandni Dilip Ganesh Hemlata Indu Jagdish Kusum Lalita Mukesh Nalini Prakash Rukmini Shankar
Tripti Urmi Vimal Yashwant Zubeida Anjali Brijesh""".split()
assert len(FRESH_NAMES) == len(set(FRESH_NAMES)) >= 44 and not set(FRESH_NAMES) & set(NAMES)

SURNAMES = """Sharma Verma Gupta Mehta Iyer Nair Reddy Rao Patel Shah Joshi Kulkarni Desai Menon
Pillai Bose Ghosh Dutta Sen Roy Kapoor Khanna Malhotra Chopra Bhatia Saxena Mishra Tiwari Pandey
Dubey Yadav Chauhan Rathore Sinha Jha Thakur Naidu Shetty Hegde Kamath""".split()
FRESH_SURNAMES = """Agarwal Bansal Goyal Jain Mittal Singhal Arora Sethi Gill Sandhu Dhillon Bajwa
Fernandes Pinto Lobo Dsouza Mukherjee Banerjee Chatterjee Ganguly Acharya Bhatt Trivedi
Vyas""".split()
assert not set(SURNAMES) & set(FRESH_SURNAMES)

CITIES = "Pune Delhi Mumbai Chennai Jaipur Kochi Nagpur Surat Bhopal Indore Patna Agra Mysore Shimla Ranchi Goa".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
COLOURS = "green red blue yellow purple orange pink brown grey white black".split()
ANIMALS = "falcon otter panda tiger heron lynx cobra bison gecko raven".split()
DEPTS = "finance legal design sales support security payroll audit".split()
FRUITS = "mango apple banana grape lemon papaya guava melon".split()
GEMS = "opal ruby topaz jade pearl amber garnet onyx".split()
CODENAMES = "Orion Lotus Comet Indigo Summit Harbor Falcon Nimbus".split()
MONTHS = "January February March April May June July August September October November December".split()
CARS = "Honda Toyota Suzuki Tata Skoda Kia Ford Nissan".split()
COMPANIES = "Acme Zenith Vertex Borealis Quanta Meridian Halcyon Pinnacle".split()
RIVERS = "Ganga Yamuna Kaveri Narmada Godavari Krishna Tapti Sutlej".split()
LANGUAGES = "Tamil Bengali Marathi Gujarati Punjabi Telugu Kannada Odia".split()
DISHES = "biryani dosa pasta noodles khichdi pulao paratha idli".split()
PETS = "parrot rabbit turtle hamster goldfish spaniel beagle kitten".split()
INSTRUMENTS = "violin sitar flute tabla guitar piano drums cello".split()
SPORTS = "cricket hockey tennis kabaddi football badminton".split()
TREES = "Oak Elm Cedar Maple Birch Willow Neem Banyan".split()

# statement, question, how to draw the slots; "v" is the answer
UNRELATED = [
    ("{n} works at the {v} office.", "Which office does {n} work at? Answer with the city only.", {"v": CITIES}),
    ("{n}'s employee number is {v}.", "What is {n}'s employee number? Answer with the number only.", {"v": 4}),
    ("The {c} warehouse closes at {v} pm.", "When does the {c} warehouse close? Answer with the hour only.", {"c": CITIES, "v": (2, 11)}),
    ("Order {k} was shipped on a {v}.", "On which day was order {k} shipped? Answer with the day only.", {"k": 4, "v": DAYS}),
    ("{n}'s favourite colour is {v}.", "What is {n}'s favourite colour? Answer with one word.", {"v": COLOURS}),
    ("The backup server is named {v}.", "What is the backup server named? Answer with one word.", {"v": ANIMALS}),
    ("The {d} team meets in room {v}.", "Which room does the {d} team meet in? Answer with the number only.", {"d": DEPTS, "v": 3}),
    ("Flight AI{k} departs from gate {v}.", "Which gate does flight AI{k} depart from? Answer with the number only.", {"k": 3, "v": 2}),
    ("The {f} shipment weighs {v} kilograms.", "How many kilograms does the {f} shipment weigh? Answer with the number only.", {"f": FRUITS, "v": 3}),
    ("{n} was born in {v}.", "In which year was {n} born? Answer with the year only.", {"v": (1950, 2005)}),
    ("The office wifi password is {v}.", "What is the office wifi password? Answer with one word.", {"v": GEMS}),
    ("Project {k} is led by {v}.", "Who leads project {k}? Answer with the name only.", {"k": CODENAMES, "v": "name"}),
    ("The {m} audit found {v} issues.", "How many issues did the {m} audit find? Answer with the number only.", {"m": MONTHS, "v": 2}),
    ("{n}'s car is a {v}.", "What make is {n}'s car? Answer with one word.", {"v": CARS}),
    ("The library opens at {v} am.", "At what hour does the library open? Answer with the number only.", {"v": (6, 11)}),
    ("Invoice {k} is owed by {v}.", "Which company owes invoice {k}? Answer with the company name only.", {"k": 4, "v": COMPANIES}),
    ("The {r} bridge is {v} metres long.", "How many metres long is the {r} bridge? Answer with the number only.", {"r": RIVERS, "v": 3}),
    ("{n} speaks {v}.", "Which language does {n} speak? Answer with one word.", {"v": LANGUAGES}),
    ("The cafeteria serves {d} on {v}s.", "On which day does the cafeteria serve {d}? Answer with the day only.", {"d": DISHES, "v": DAYS}),
    ("Printer {k} is on floor {v}.", "Which floor is printer {k} on? Answer with the number only.", {"k": 2, "v": (1, 9)}),
    ("The annual picnic is held in {v}.", "In which month is the annual picnic held? Answer with the month only.", {"v": MONTHS}),
    ("{n}'s pet is a {v}.", "What kind of pet does {n} have? Answer with one word.", {"v": PETS}),
    ("The safe code is {v}.", "What is the safe code? Answer with the number only.", {"v": 4}),
    ("{n} plays the {v}.", "Which instrument does {n} play? Answer with one word.", {"v": INSTRUMENTS}),
    ("The {s} match starts at {v} pm.", "At what hour does the {s} match start? Answer with the number only.", {"s": SPORTS, "v": (1, 11)}),
    ("The parking fee is {v} rupees per hour.", "What is the parking fee per hour? Answer with the number only.", {"v": 2}),
    ("{n} lives on {v} Street.", "Which street does {n} live on? Answer with the street name only.", {"v": TREES}),
]

ATTRS = """account limit|employee number|badge number|locker number|desk number|parking slot
extension number|policy number|ticket number|room number|voucher code|bonus amount
travel budget|loan balance|member number|token number|invoice total|order count
rent amount|meter reading|file number|seat number|batch number|credit score""".replace("\n", "|").split("|")

NUM_ONLY = " Answer with the number only."
UNKNOWN = " Answer with the number only, or 'unknown' if it is not in the records."


def _rng(*parts) -> random.Random:
    return random.Random(":".join(str(p) for p in parts))


def _draw(rng, spec, names):
    if spec == "name":
        return names.pop()
    if isinstance(spec, int):
        return str(rng.randrange(10 ** (spec - 1), 10 ** spec))
    if isinstance(spec, tuple):
        return str(rng.randint(*spec))
    return rng.choice(spec)


def records(seed: int, kind: str, ctx: int, n: int, fresh: bool = False) -> list[dict]:
    """n records for one context. Each is {id, text, subject, value, question,
    kind}. The id is the record's place in the list, starting at 1; nothing
    else in the text depends on the place."""
    rng = _rng(seed, kind, ctx)
    names = FRESH_NAMES[:] if fresh else NAMES[:]
    rng.shuffle(names)
    spare = [names.pop() for _ in range(24)]  # never in the records: for "absent" questions
    out = []
    if kind == "template":
        values = rng.sample(range(1000, 10000), n)
        for i in range(n):
            name = names.pop()
            out.append({"subject": name, "value": str(values[i]), "ak": "num",
                        "body": f"{name}'s account limit is {values[i]} rupees.",
                        "question": f"What is {name}'s account limit?", "tail": NUM_ONLY})
    elif kind == "entity":
        name = names.pop()
        attrs = rng.sample(ATTRS, n)
        values = rng.sample(range(1000, 10000), n)
        for i in range(n):
            out.append({"subject": attrs[i], "value": str(values[i]), "ak": "num",
                        "body": f"{name}'s {attrs[i]} is {values[i]}.",
                        "question": f"What is {name}'s {attrs[i]}?", "tail": NUM_ONLY})
    elif kind == "hard":
        firsts = [names.pop() for _ in range((n + 1) // 2)] * 2
        lasts = rng.sample(FRESH_SURNAMES if fresh else SURNAMES, n)
        values = rng.sample(range(1000, 10000), n)
        order = list(range(n))
        rng.shuffle(order)
        for i, j in enumerate(order):
            name = f"{firsts[j]} {lasts[i]}"
            out.append({"subject": name, "value": str(values[i]), "ak": "num",
                        "body": f"{name}'s account limit is {values[i]} rupees.",
                        "question": f"How much may {name} spend at most?", "tail": NUM_ONLY})
    elif kind == "unrelated":
        used = set()
        for stmt, q, slots in rng.sample(UNRELATED, n):
            f = {}
            for key, spec in slots.items():
                for _ in range(50):
                    val = _draw(rng, spec, names)
                    if key == "v" or val not in used:
                        break
                f[key] = val
                if key != "v":
                    used.add(val)
            if "{n}" in stmt:
                f["n"] = names.pop()
            ak = "num" if f["v"].isdigit() else "word"
            question, tail = q.split("? ")
            out.append({"subject": f.get("n") or f.get("k") or stmt, "value": f["v"], "ak": ak,
                        "body": stmt.format(**f), "question": question.format(**f) + "?",
                        "tail": " " + tail})
    else:
        raise ValueError(kind)
    for i, r in enumerate(out):
        r["id"] = i + 1
        r["text"] = f"Record {i + 1}: {r['body']}"
    out[0]["spare"] = spare
    return out


def bucket(i: int, n: int) -> str:
    """Where record i of n sits: first, middle or last third."""
    if n == 2:
        return "start" if i == 0 else "end"
    return "start" if i < n / 3 else ("end" if i >= n - n / 3 else "middle")


def lookups(seed, recs, n: int, per: int, tag="") -> list[dict]:
    """Up to `per` single-record questions over the first n records, spread
    evenly over the three position buckets."""
    rng = _rng(seed, "lookup", tag, recs[0]["text"], n)
    by = {"start": [], "middle": [], "end": []}
    for i in range(n):
        by[bucket(i, n)].append(i)
    for v in by.values():
        rng.shuffle(v)
    picks = []
    while len(picks) < min(per, n):
        for b in ("start", "middle", "end"):
            if by[b] and len(picks) < min(per, n):
                picks.append(by[b].pop())
    return [{"type": "lookup", "q": recs[i]["question"] + recs[i]["tail"], "gold": recs[i]["value"],
             "ak": recs[i]["ak"], "target": [i], "bucket": bucket(i, n), "rel": i / max(1, n - 1)}
            for i in picks]


def compares(seed, recs, n: int, per: int) -> list[dict]:
    rng = _rng(seed, "compare", recs[0]["text"], n)
    out = []
    for _ in range(per):
        i, j = rng.sample(range(n), 2)
        a, b = recs[i], recs[j]
        gold, other = (a, b) if int(a["value"]) > int(b["value"]) else (b, a)
        out.append({"type": "compare",
                    "q": f"Whose account limit is higher, {a['subject']} or {b['subject']}? Answer with the name only.",
                    "gold": gold["subject"], "other": other["subject"], "ak": "pick",
                    "target": [i, j], "bucket": "-"})
    return out


def counts(seed, recs, n: int, per: int) -> list[dict]:
    """How many of the first n records are above a threshold. The threshold
    is placed so the answer is spread evenly over 0..min(5, n)."""
    rng = _rng(seed, "count", recs[0]["text"], n)
    vals = sorted((int(r["value"]) for r in recs[:n]), reverse=True)
    out = []
    for _ in range(per):
        c = rng.randint(0, min(5, n))
        hi = vals[c - 1] if c > 0 else 10000
        lo = vals[c] if c < n else 999
        thr = rng.randint(lo, hi - 1)
        out.append({"type": "count",
                    "q": f"How many records have an account limit above {thr}? Answer with the number only.",
                    "gold": str(c), "ak": "num", "target": [], "bucket": "-"})
    return out


def absents(seed, recs, n: int, per: int) -> list[dict]:
    """Half ask about a person who is not in the records (the right answer
    is 'unknown'), half about one who is, with the same wording."""
    rng = _rng(seed, "absent", recs[0]["text"], n)
    out = []
    for name in rng.sample(recs[0]["spare"], per // 2):
        out.append({"type": "absent", "q": f"What is {name}'s account limit?" + UNKNOWN,
                    "gold": "unknown", "ak": "unknown", "target": [], "bucket": "-"})
    for q in lookups(seed, recs, n, per - per // 2, "present"):
        i = q["target"][0]
        out.append({**q, "type": "present", "q": recs[i]["question"] + UNKNOWN})
    return out


def numbers(text: str) -> list[str]:
    return re.findall(r"\d+", text.replace(",", ""))


def score(q: dict, out: str) -> bool:
    ak = q["ak"]
    if ak == "num":
        nums = numbers(out)
        return bool(nums) and nums[0] == q["gold"]
    if ak == "word":
        return re.search(rf"\b{re.escape(q['gold'])}\b", out, re.I) is not None
    if ak == "pick":
        has = lambda w: re.search(rf"\b{re.escape(w)}\b", out, re.I) is not None  # noqa: E731
        return has(q["gold"]) and not has(q["other"])
    if ak == "unknown":
        return "unknown" in out.lower() and not numbers(out)
    raise ValueError(ak)


def exact(q: dict, out: str) -> bool:
    """The stricter reading: the answer is the gold value and nothing else
    (case, surrounding space and a final full stop aside)."""
    if q["ak"] == "unknown":
        return out.strip().strip(".'\"").lower() == "unknown"
    return out.strip().rstrip(".").lower() == q["gold"].lower()
